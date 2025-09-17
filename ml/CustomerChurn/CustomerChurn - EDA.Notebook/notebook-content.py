# Fabric notebook source

# METADATA ********************

# META {
# META   "kernel_info": {
# META     "name": "synapse_pyspark"
# META   },
# META   "dependencies": {}
# META }

# MARKDOWN ********************

# # Customer Churn Prediction with Olist Dataset
# 
# This notebook implements a comprehensive customer churn prediction pipeline using the Olist Brazilian e-commerce dataset. The pipeline includes:
# 
# 1. **Data Integration**: Merging multiple Olist tables to create customer features
# 2. **Feature Engineering**: Creating RFM (Recency, Frequency, Monetary) and behavioral features
# 3. **Safe Data Splitting**: Time-based splitting to prevent data leakage
# 4. **Preprocessing Pipeline**: Scikit-learn pipeline for data transformation
# 5. **AutoML Training**: Using FLAML for automated model selection and hyperparameter tuning
# 6. **Model Evaluation**: Comprehensive evaluation with multiple metrics
# 
# ## Dataset Schema Overview
# 
# The Olist dataset contains:
# - **Orders**: Core order information with timestamps
# - **Customers**: Customer details and location
# - **Order Items**: Individual items within orders
# - **Products**: Product information and categories
# - **Sellers**: Seller information
# - **Payments**: Payment methods and values
# - **Reviews**: Customer satisfaction scores
# - **Geolocation**: Brazilian zip code coordinates


# CELL ********************

import logging
import warnings
from datetime import timedelta

import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import notebookutils
import numpy as np
import pandas as pd
import seaborn as sns
from flaml import AutoML
from pyspark.sql import functions as F
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sempy import fabric

# Suppress warnings for cleaner output
logging.getLogger('synapse.ml').setLevel(logging.CRITICAL)
logging.getLogger('mlflow.utils').setLevel(logging.CRITICAL)
warnings.simplefilter('ignore', category=FutureWarning)
warnings.simplefilter('ignore', category=UserWarning)

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

# Load all Olist tables from the Raw lakehouse
raw_lakehouse = notebookutils.lakehouse.get("Gold", workspaceId=fabric.resolve_workspace_id("SLDemo - BI"))
raw_lakehouse_path = raw_lakehouse["properties"]["abfsPath"]

# Load all tables
orders_df = spark.read.format("delta").load(f"{raw_lakehouse_path}/Tables/Orders")
customers_df = spark.read.format("delta").load(f"{raw_lakehouse_path}/Tables/Customers")
products_df = spark.read.format("delta").load(f"{raw_lakehouse_path}/Tables/Products")
sellers_df = spark.read.format("delta").load(f"{raw_lakehouse_path}/Tables/Sellers")
payments_df = spark.read.format("delta").load(f"{raw_lakehouse_path}/Tables/Payments")
reviews_df = spark.read.format("delta").load(f"{raw_lakehouse_path}/Tables/Reviews")

print("Data loaded successfully!")
print(f"Orders: {orders_df.count():,} records")
print(f"Customers: {customers_df.count():,} records")
print(f"Products: {products_df.count():,} records")
print(f"Sellers: {sellers_df.count():,} records")
print(f"Payments: {payments_df.count():,} records")
print(f"Reviews: {reviews_df.count():,} records")

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

# MARKDOWN ********************

# ## Step 3: Data Integration and Feature Engineering

# CELL ********************

def create_customer_features(orders_df, customers_df, products_df, 
                           sellers_df, payments_df, reviews_df, churn_threshold_days=90):
    """
    Create comprehensive customer features for churn prediction.
    
    Args:
        churn_threshold_days: Days without purchase to consider customer as churned
    
    Returns:
        DataFrame with customer features and churn labels
    """
    
    # Convert timestamps to proper format
    orders_df = orders_df.withColumn("order_purchase_timestamp", 
                                   F.to_timestamp("order_purchase_timestamp"))
    
    # Get the latest order date for reference
    latest_order_date = orders_df.agg(F.max("order_purchase_timestamp")).collect()[0][0]
    cutoff_date = latest_order_date - timedelta(days=churn_threshold_days)
    
    print(f"Latest order date: {latest_order_date}")
    print(f"Churn cutoff date: {cutoff_date}")
    
    # Create customer order summary
    customer_orders = orders_df.filter(
        F.col("order_status") == "delivered"
    ).groupBy("customer_id").agg(
        F.count("order_id").alias("total_orders"),
        F.min("order_purchase_timestamp").alias("first_order_date"),
        F.max("order_purchase_timestamp").alias("last_order_date"),
        F.countDistinct("order_id").alias("unique_orders")
    )
    
    # Calculate days since last order
    customer_orders = customer_orders.withColumn(
        "days_since_last_order",
        F.datediff(F.lit(latest_order_date), F.col("last_order_date"))
    )
    
    # Create churn label (1 if churned, 0 if active)
    customer_orders = customer_orders.withColumn(
        "is_churned",
        F.when(F.col("days_since_last_order") > churn_threshold_days, 1).otherwise(0)
    )
    
    # Join with customer details
    customer_features = customer_orders.join(
        customers_df, "customer_id", "left"
    )
    
    # Add order value features
    order_values = orders_df.groupBy("customer_id").agg(
        F.sum("price").alias("total_spent"),
        F.avg("price").alias("avg_order_value"),
        F.sum("freight_value").alias("total_freight"),
        F.count("order_item_id").alias("total_items_purchased"),
        F.countDistinct("product_id").alias("unique_products_purchased"),
        F.countDistinct("seller_id").alias("unique_sellers_used")
    )
    
    customer_features = customer_features.join(order_values, "customer_id", "left")
    
    # Add payment features
    payment_features = payments_df.join(
        orders_df.select("order_id", "customer_id"),
        "order_id"
    ).groupBy("customer_id").agg(
        F.countDistinct("payment_type").alias("payment_methods_used"),
        F.avg("payment_installments").alias("avg_installments"),
        F.max("payment_installments").alias("max_installments"),
        F.sum("payment_value").alias("total_payment_value")
    )
    
    customer_features = customer_features.join(payment_features, "customer_id", "left")
    
    # Add review features
    review_features = reviews_df.join(
        orders_df.select("order_id", "customer_id"),
        "order_id"
    ).groupBy("customer_id").agg(
        F.avg("review_score").alias("avg_review_score"),
        F.count("review_id").alias("total_reviews"),
        F.sum(F.when(F.col("review_score") <= 2, 1).otherwise(0)).alias("negative_reviews")
    )
    
    customer_features = customer_features.join(review_features, "customer_id", "left")
    
    # Add product category diversity
    category_features = orders_df.join(
        products_df, "product_id"
    ).groupBy("customer_id").agg(
        F.countDistinct("product_category_name").alias("product_categories_purchased")
    )
    
    customer_features = customer_features.join(category_features, "customer_id", "left")
    
    # Calculate RFM features
    customer_features = customer_features.withColumn(
        "customer_tenure_days",
        F.datediff(F.col("last_order_date"), F.col("first_order_date"))
    )
    
    # Calculate frequency (orders per month)
    customer_features = customer_features.withColumn(
        "orders_per_month",
        F.col("total_orders") / (F.col("customer_tenure_days") / 30.0 + 1)
    )
    
    # Calculate recency score (inverse of days since last order)
    customer_features = customer_features.withColumn(
        "recency_score",
        1.0 / (F.col("days_since_last_order") + 1)
    )
    
    # Calculate monetary score (total spent)
    customer_features = customer_features.withColumn(
        "monetary_score",
        F.col("total_spent")
    )
    
    # Calculate frequency score (total orders)
    customer_features = customer_features.withColumn(
        "frequency_score",
        F.col("total_orders")
    )
    
    return customer_features

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

# Create customer features
print("Creating customer features...")
customer_features_df = create_customer_features(
    orders_df, customers_df, products_df, 
    sellers_df, payments_df, reviews_df, churn_threshold_days=90
)

# Convert to Pandas for easier manipulation
customer_data = customer_features_df.toPandas()

print(f"Customer features created: {len(customer_data):,} customers")
print(f"Churn rate: {customer_data['is_churned'].mean():.2%}")

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

# Display basic statistics
print("Dataset Overview:")
print(f"Total customers: {len(customer_data):,}")
print(f"Churned customers: {customer_data['is_churned'].sum():,}")
print(f"Active customers: {(customer_data['is_churned'] == 0).sum():,}")
print(f"Churn rate: {customer_data['is_churned'].mean():.2%}")

# Display feature statistics
print("\nFeature Statistics:")
print(customer_data.describe())

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

# Visualize churn distribution
plt.figure(figsize=(12, 8))

# Churn distribution
plt.subplot(2, 3, 1)
customer_data['is_churned'].value_counts().plot(kind='bar')
plt.title('Churn Distribution')
plt.xlabel('Churned (1) vs Active (0)')
plt.ylabel('Count')

# Days since last order distribution
plt.subplot(2, 3, 2)
plt.hist(customer_data['days_since_last_order'], bins=50, alpha=0.7)
plt.title('Days Since Last Order')
plt.xlabel('Days')
plt.ylabel('Count')

# Total spent distribution
plt.subplot(2, 3, 3)
plt.hist(customer_data['total_spent'], bins=50, alpha=0.7)
plt.title('Total Spent Distribution')
plt.xlabel('Total Spent')
plt.ylabel('Count')

# Orders per month
plt.subplot(2, 3, 4)
plt.hist(customer_data['orders_per_month'], bins=50, alpha=0.7)
plt.title('Orders per Month')
plt.xlabel('Orders/Month')
plt.ylabel('Count')

# Average review score
plt.subplot(2, 3, 5)
plt.hist(customer_data['avg_review_score'], bins=20, alpha=0.7)
plt.title('Average Review Score')
plt.xlabel('Review Score')
plt.ylabel('Count')

# Customer tenure
plt.subplot(2, 3, 6)
plt.hist(customer_data['customer_tenure_days'], bins=50, alpha=0.7)
plt.title('Customer Tenure (Days)')
plt.xlabel('Days')
plt.ylabel('Count')

plt.tight_layout()
plt.show()

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# MARKDOWN ********************

# ## Step 5: Data Preprocessing Pipeline

# CELL ********************

def create_preprocessing_pipeline():
    """
    Create a comprehensive preprocessing pipeline using scikit-learn.
    """
    
    # Define feature columns
    numerical_features = [
        'total_orders',# 'days_since_last_order', 
        'total_spent', 'avg_order_value',
        'total_freight', 'total_items_purchased', 'unique_products_purchased',
        'unique_sellers_used', 'payment_methods_used', 'avg_installments',
        'max_installments', 'total_payment_value', 'avg_review_score',
        'total_reviews', 'negative_reviews', 'product_categories_purchased',
        'customer_tenure_days', 'orders_per_month', #'recency_score',
        'monetary_score', 'frequency_score'
    ]
    
    categorical_features = [
        'customer_city', 'customer_state'
    ]
    
    # Numerical preprocessing
    numerical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    # Categorical preprocessing
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    # Combine preprocessors
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, numerical_features),
            ('cat', categorical_transformer, categorical_features)
        ],
        remainder='drop'  # Drop any columns not specified
    )
    
    return preprocessor, numerical_features, categorical_features

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# MARKDOWN ********************

# ## Step 6: Safe Data Splitting (Time-based)

# CELL ********************

def safe_time_based_split(data, target_col='is_churned', test_size=0.2, val_size=0.2):
    """
    Perform time-based data splitting to prevent data leakage.
    Uses customer_tenure_days as a proxy for time ordering.
    """
    
    # Sort by customer tenure (proxy for time)
    data_sorted = data.sort_values('customer_tenure_days')
    
    # Calculate split indices
    n_samples = len(data_sorted)
    test_start = int(n_samples * (1 - test_size))
    val_start = int(n_samples * (1 - test_size - val_size))
    
    # Split the data
    train_data = data_sorted.iloc[:val_start]
    val_data = data_sorted.iloc[val_start:test_start]
    test_data = data_sorted.iloc[test_start:]
    
    print(f"Training set: {len(train_data):,} samples ({len(train_data)/n_samples:.1%})")
    print(f"Validation set: {len(val_data):,} samples ({len(val_data)/n_samples:.1%})")
    print(f"Test set: {len(test_data):,} samples ({len(test_data)/n_samples:.1%})")
    
    # Check churn distribution in each set
    print("\nChurn rates:")
    print(f"Training: {train_data[target_col].mean():.2%}")
    print(f"Validation: {val_data[target_col].mean():.2%}")
    print(f"Test: {test_data[target_col].mean():.2%}")
    
    return train_data, val_data, test_data

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

# Perform safe time-based splitting
train_data, val_data, test_data = safe_time_based_split(
    customer_data, target_col='is_churned', test_size=0.2, val_size=0.2
)


# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# MARKDOWN ********************

# ## Step 7: Prepare Features and Targets

# CELL ********************

# Create preprocessing pipeline
preprocessor, numerical_features, categorical_features = create_preprocessing_pipeline()

# Prepare features and targets
def prepare_features_targets(data, target_col='is_churned'):
    """Prepare features and targets for training."""
    X = data.drop(columns=[target_col, 'customer_id', 'customer_unique_id', 
                          'first_order_date', 'last_order_date', "recency_score", "days_since_last_order"])
    y = data[target_col]
    return X, y

# Prepare training data
X_train, y_train = prepare_features_targets(train_data)
X_val, y_val = prepare_features_targets(val_data)
X_test, y_test = prepare_features_targets(test_data)

print(f"Training features shape: {X_train.shape}")
print(f"Validation features shape: {X_val.shape}")
print(f"Test features shape: {X_test.shape}")

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

# Set up MLflow experiment
mlflow.set_experiment("Customer_Churn_Prediction")

# Initialize FLAML AutoML
automl = AutoML()

# Configure AutoML settings
automl_settings = {
    "time_budget": 10,  # 5 minutes for demonstration
    "metric": 'roc_auc',  # Use ROC AUC for imbalanced data
    "task": 'classification',
    "log_file_name": 'customer_churn_automl.log',
    "estimator_list": ['xgboost'],#, 'rf', 'svc', 'lrl2', 'lrl1'],
    "eval_method": 'holdout',
    # Already done
    "skip_transform": True,
    "split_ratio": 0.2,
    # parallell search
    # "use_spark": True,
    "seed": 42,
    "verbose": 1
}

print("Starting FLAML AutoML training...")
print(f"Settings: {automl_settings}")

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

# Create the full pipeline with preprocessing and AutoML
full_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('automl', automl)
])

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

# Start MLflow run
with mlflow.start_run(run_name="customer_churn_automl") as run:
    
    # Fit the pipeline
    print("Fitting preprocessing and AutoML pipeline...")
    full_pipeline.fit(X_train, y_train, **{f"automl__{key}": val for key, val in automl_settings.items()})

    # Log the full pipeline
    mlflow.sklearn.log_model(
        sk_model=full_pipeline,
        artifact_path="model",
        registered_model_name="CustomerChurnPipeline"  # Optional: register under this name
    )

    
    # Get the best model
    best_model = full_pipeline.named_steps['automl'].model
    best_estimator = full_pipeline.named_steps['automl'].best_estimator
    
    print(f"Best model: {best_estimator}")
    print(f"Best score: {full_pipeline.named_steps['automl'].best_loss}")
    
    # Log model parameters
    mlflow.log_params(automl_settings)
    mlflow.log_param("best_estimator", str(best_estimator))
    mlflow.log_param("best_score", full_pipeline.named_steps['automl'].best_loss)

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

preds

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

from mlflow.models.signature import infer_signature

preds = pd.Series(full_pipeline.predict(X_train))

signature = infer_signature(X_train, preds)
signature

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

# Log the model with signature
mlflow.sklearn.log_model(
    sk_model=full_pipeline,
    artifact_path="model",
    registered_model_name="CustomerChurnPipeline",
    signature=signature,
    input_example=X_train.head()
)


# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

model_uri = f"runs:/{run.info.run_id}/model"
mlflow.register_model(model_uri, "CustomerChurnPipeline")

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

mlflow.get_m

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# MARKDOWN ********************

# ## Step 9: Model Evaluation

# CELL ********************

# Make predictions
y_train_pred = full_pipeline.predict(X_train)
y_val_pred = full_pipeline.predict(X_val)
y_test_pred = full_pipeline.predict(X_test)

# Get prediction probabilities
y_train_proba = full_pipeline.predict_proba(X_train)[:, 1]
y_val_proba = full_pipeline.predict_proba(X_val)[:, 1]
y_test_proba = full_pipeline.predict_proba(X_test)[:, 1]

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

# Calculate evaluation metrics
def evaluate_model(y_true, y_pred, y_proba, dataset_name):
    """Calculate comprehensive evaluation metrics."""
    
    # Classification report
    print(f"\n{classification_report(y_true, y_pred)}")
    
    # ROC AUC
    roc_auc = roc_auc_score(y_true, y_proba)
    print(f"ROC AUC: {roc_auc:.4f}")
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    print(f"Confusion Matrix:\n{cm}")
    
    return {
        'roc_auc': roc_auc,
        'confusion_matrix': cm,
        'classification_report': classification_report(y_true, y_pred, output_dict=True)
    }

# Evaluate on all datasets
print("=== TRAINING SET EVALUATION ===")
train_metrics = evaluate_model(y_train, y_train_pred, y_train_proba, "Training")

print("\n=== VALIDATION SET EVALUATION ===")
val_metrics = evaluate_model(y_val, y_val_pred, y_val_proba, "Validation")

print("\n=== TEST SET EVALUATION ===")
test_metrics = evaluate_model(y_test, y_test_pred, y_test_proba, "Test")

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

# Visualize results
plt.figure(figsize=(15, 10))

# ROC Curves
plt.subplot(2, 3, 1)
fpr_train, tpr_train, _ = roc_curve(y_train, y_train_proba)
fpr_val, tpr_val, _ = roc_curve(y_val, y_val_proba)
fpr_test, tpr_test, _ = roc_curve(y_test, y_test_proba)

plt.plot(fpr_train, tpr_train, label=f'Training (AUC = {train_metrics["roc_auc"]:.3f})')
plt.plot(fpr_val, tpr_val, label=f'Validation (AUC = {val_metrics["roc_auc"]:.3f})')
plt.plot(fpr_test, tpr_test, label=f'Test (AUC = {test_metrics["roc_auc"]:.3f})')
plt.plot([0, 1], [0, 1], 'k--', label='Random')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curves')
plt.legend()

# Confusion Matrices
plt.subplot(2, 3, 2)
sns.heatmap(train_metrics['confusion_matrix'], annot=True, fmt='d', cmap='Blues')
plt.title('Training Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')

plt.subplot(2, 3, 3)
sns.heatmap(val_metrics['confusion_matrix'], annot=True, fmt='d', cmap='Blues')
plt.title('Validation Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')

plt.subplot(2, 3, 4)
sns.heatmap(test_metrics['confusion_matrix'], annot=True, fmt='d', cmap='Blues')
plt.title('Test Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')

# Feature Importance (if available)
plt.subplot(2, 3, 5)
if hasattr(best_model, 'feature_importances_'):
    # Get feature names after preprocessing
    feature_names = numerical_features + list(preprocessor.named_transformers_['cat'].get_feature_names_out(categorical_features))
    importances = best_model.feature_importances_
    
    # Sort and plot top 15 features
    indices = np.argsort(importances)[::-1][:15]
    plt.barh(range(15), importances[indices])
    plt.yticks(range(15), [feature_names[i] for i in indices])
    plt.xlabel('Feature Importance')
    plt.title('Top 15 Feature Importances')
    plt.gca().invert_yaxis()

# Prediction Distribution
plt.subplot(2, 3, 6)
plt.hist(y_test_proba[y_test == 0], bins=30, alpha=0.7, label='Non-Churned', density=True)
plt.hist(y_test_proba[y_test == 1], bins=30, alpha=0.7, label='Churned', density=True)
plt.xlabel('Predicted Probability')
plt.ylabel('Density')
plt.title('Prediction Probability Distribution')
plt.legend()

plt.tight_layout()
plt.show()

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

# Feature importance analysis
if hasattr(best_model, 'feature_importances_'):
    feature_names = numerical_features + list(preprocessor.named_transformers_['cat'].get_feature_names_out(categorical_features))
    importances = best_model.feature_importances_
    
    # Create feature importance DataFrame
    feature_importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values('importance', ascending=False)
    
    print("Top 20 Most Important Features:")
    print(feature_importance_df.head(20))
    
    # Business insights
    print("\n=== BUSINESS INSIGHTS ===")
    print("Key factors that predict customer churn:")
    
    top_features = feature_importance_df.head(10)
    for idx, row in top_features.iterrows():
        feature = row['feature']
        importance = row['importance']
        print(f"- {feature}: {importance:.4f}")

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

import mlflow
from mlflow.tracking import MlflowClient

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

# Initialize MLflow client
client = MlflowClient()

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

client.update_model_version(
    name=model_name,
    version=model_version.version,
    description=description
)

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

runs = mlflow.search_runs(experiment_names=["Customer_Churn_Prediction"])
run = runs[runs["run_id"]=="5a505a59-14ec-46aa-a4ea-76f5379fa5e6"].to_dict()
run

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

model_version = mlflow.register_model(
    f"runs:/{final_model_run_id}/als_final_model",
    model_name
)

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

client.update_model_version(
    name=model_name,
    version=model_version.version,
    description=description
)

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

client.register_model()

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

model_uri = "runs:/{}".format(run['run_id'][4])
mv = mlflow.register_model(model_uri, "customer-churn-model")

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************


# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

# Get the latest model version from the registry
model_name = "churn-model"
latest_version = max([int(mv.version) for mv in client.search_model_versions(f"name='{model_name}'")])
model_version = client.get_model_version(model_name, str(latest_version))

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

client.search

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

# Get the final model run ID
final_model_run_id = mlflow.active_run().info.run_id

print(f"Final model trained and logged to MLflow. Run ID: {final_model_run_id}")

# Register the model in the MLflow Model Registry
model_name = "ProductRecommender"
model_version = mlflow.register_model(
    f"runs:/{final_model_run_id}/als_final_model",
    model_name
)

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

client.re

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

# Save the trained pipeline
model_path = "/lakehouse/default/Files/customer_churn_model"
full_pipeline.named_steps['automl'].model.booster.save_model(f"{model_path}/model.json")

# Save feature importance
if hasattr(best_model, 'feature_importances_'):
    feature_importance_df.to_csv(f"{model_path}/feature_importance.csv", index=False)

# Save evaluation results
results = {
    'train_roc_auc': train_metrics['roc_auc'],
    'val_roc_auc': val_metrics['roc_auc'],
    'test_roc_auc': test_metrics['roc_auc'],
    'best_estimator': str(best_estimator),
    'churn_rate': customer_data['is_churned'].mean(),
    'total_customers': len(customer_data)
}

import json

with open(f"{model_path}/evaluation_results.json", 'w') as f:
    json.dump(results, f, indent=2)

print("Model and results saved successfully!")
print(f"Model saved to: {model_path}")

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# MARKDOWN ********************

# ## Step 12: Model Deployment Example

# CELL ********************

def predict_customer_churn(customer_data, model_pipeline, threshold=0.5):
    """
    Predict churn probability for new customers.
    
    Args:
        customer_data: DataFrame with customer features
        model_pipeline: Trained pipeline
        threshold: Probability threshold for churn classification
    
    Returns:
        DataFrame with predictions and probabilities
    """
    
    # Make predictions
    predictions = model_pipeline.predict(customer_data)
    probabilities = model_pipeline.predict_proba(customer_data)[:, 1]
    
    # Create results DataFrame
    results = customer_data.copy()
    results['churn_probability'] = probabilities
    results['predicted_churn'] = predictions
    results['risk_level'] = pd.cut(probabilities, 
                                 bins=[0, 0.3, 0.7, 1.0], 
                                 labels=['Low', 'Medium', 'High'])
    
    return results

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

# Example usage with test data
print("Example: Predicting churn for test customers...")
test_predictions = predict_customer_churn(X_test, full_pipeline)

# Show high-risk customers
high_risk_customers = test_predictions[test_predictions['risk_level'] == 'High']
print(f"\nHigh-risk customers identified: {len(high_risk_customers)}")

if len(high_risk_customers) > 0:
    print("\nTop 5 high-risk customers:")
    print(high_risk_customers[['churn_probability', 'predicted_churn', 'risk_level']].head())

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

print("=== CUSTOMER CHURN PREDICTION PIPELINE COMPLETED ===")
print("\nModel Performance:")
print(f"- Training ROC AUC: {train_metrics['roc_auc']:.4f}")
print(f"- Validation ROC AUC: {val_metrics['roc_auc']:.4f}")
print(f"- Test ROC AUC: {test_metrics['roc_auc']:.4f}")

print("\nDataset Statistics:")
print(f"- Total customers: {len(customer_data):,}")
print(f"- Churn rate: {customer_data['is_churned'].mean():.2%}")
print(f"- Training samples: {len(X_train):,}")
print(f"- Test samples: {len(X_test):,}")

print(f"\nBest Model: {best_estimator}")

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }
