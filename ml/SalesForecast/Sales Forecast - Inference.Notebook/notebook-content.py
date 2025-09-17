# Fabric notebook source

# METADATA ********************

# META {
# META   "kernel_info": {
# META     "name": "synapse_pyspark"
# META   },
# META   "dependencies": {
# META     "lakehouse": {
# META       "default_lakehouse_name": "",
# META       "default_lakehouse_workspace_id": ""
# META     }
# META   }
# META }

# MARKDOWN ********************

# # Perform daily sales forecast
# #### 1. Load full dataset
# #### 2. Prepare dataset
# #### 2. Retrain model with AutoML on all of the data 
# #### 4. Predict next time horizon based on regression
# #### 5. Save predictions to Lakehouse

# CELL ********************

# MAGIC %%configure
# MAGIC {
# MAGIC     "defaultLakehouse": { 
# MAGIC         "name": "ML"
# MAGIC     }
# MAGIC }

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

import logging
import warnings
import pyspark.sql.functions as F
from datetime import datetime, timedelta, timezone
from sempy import fabric
import pandas as pd
import mlflow
 
logging.getLogger('synapse.ml').setLevel(logging.CRITICAL)
logging.getLogger('mlflow.utils').setLevel(logging.CRITICAL)
warnings.simplefilter('ignore', category=FutureWarning)
warnings.simplefilter('ignore', category=UserWarning)

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# MARKDOWN ********************

# ### Load and process Data

# CELL ********************

# # Get latest dates with sales, 
# # What the test data is depends on the type of model used
# df = spark.sql("""
#         SELECT 
#             DATE(`Date[Date]`) as `date`,
#             SUM(`Total Sales`) as sales            
#         FROM 
#             pbi.`Sales & Leads`.`_Metrics`
#         WHERE
#             `Date[Date]` BETWEEN MAKE_DATE(2017, 01, 01) AND MAKE_DATE(2018, 08, 30)
#             AND `Orders[order_status]` IN ('delivered')
#         GROUP BY `Date[Date]`
#         ORDER BY `Date[Date]` ASC
#     """)

# df
gold_lh = notebookutils.lakehouse.get("Gold", workspaceId=fabric.resolve_workspace_id("SLDemo - BI"))
# TODO: use ML_Sales
df = spark.read.load(f"{gold_lh.properties['abfsPath']}/Tables/Sales_Daily")
display(df)

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

# Alternative using spark
# df = spark.sql("SELECT * FROM pbi.`Sales & Leads`.`Orders`")
# pdf = df
# time_horizon = 31
# test_data_raw = (pdf
#                 .filter(F.col("order_status") == 'delivered').select("price", "order_purchase_timestamp")
#                 .filter(F.year(F.col("order_purchase_timestamp")) >= 2017)
#                 .filter(~((F.year(F.col("order_purchase_timestamp")) == 2018)&(F.month(F.col("order_purchase_timestamp"))==9)))
#                 .withColumnsRenamed({"price": "sales", "order_purchase_timestamp": "date"})
#                 .select("date", "sales")
#                 .groupBy(F.col("date").cast("date").alias("date")).sum().alias("sales")
#                 .sort(F.col("date").desc())
#                 .limit(time_horizon)
#                 .withColumn("date", F.to_date("date"))
#                 .toPandas()
#                 .set_index("date"))
# # test_data
# # test_data.set_index('date', inplace=True)
# test_data = test_data_raw.copy().bfill().ffill().reset_index()[["date"]]#.resample('D').sum()[["date"]] # makes sure there are no missing values
# test_data

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

# Requries some overlap due to the regression of arima
# also backfill due to limitation of spark native connector seemingly
pdf = df.toPandas()

# Convert 'date' column to datetime
pdf['date'] = pd.to_datetime(pdf['date'])

last_date = pdf["date"].max()
time_horizon = 31
# Retrieve some history to regress on
future_dates = pd.date_range(start=last_date - timedelta(days=time_horizon-1), periods=time_horizon*2, freq='D')
test_df = pd.DataFrame({'date': future_dates}).reset_index(drop=True)
test_df

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# MARKDOWN ********************

# ### Load latest model

# CELL ********************


model_name = "sales-forecast-daily"
client = mlflow.client.MlflowClient()
registered_model = client.get_registered_model(model_name)
latest_version = model.latest_versions[0]

registered_model, latest_version

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

# Optionally use MLFlowTransformer
# import mlflow
# from synapse.ml.predict import MLFlowTransformer
# spark.conf.set("spark.synapse.ml.predict.enabled", "true")


# transformer = MLFlowTransformer(
#     inputCols=["date"], # Your input columns here
#     outputCol="sales_", # Your new column name here
#     modelName=model_name,
#     modelVersion=latest_version.version, # Your model version here  
# )

# display(model.transform(spark.createDataFrame(test_df)))

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

# Alternative manually loading as pyfunc
model_uri = f"{latest_version.source}"
model_default = mlflow.pyfunc.load_model(model_uri=model_uri)

# Get predictions
predictions_raw = model_default.predict(test_df).tail(time_horizon)

# Post-process predictions
predictions = predictions_raw.rename("predicted_sales").reset_index().rename(columns={"index": "date"}).assign(
        prediction_ts=datetime.now(timezone.utc),
        datekey = predictions_raw.index.strftime('%Y%m%d').astype(int)
        )


# Save predictions
display(predictions)
lakehouse = notebookutils.lakehouse.get("ML")
spark.createDataFrame(predictions).write.format("delta").mode("append").save(f"{lakehouse['properties']['abfsPath']}/Tables/sales_forecast")

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }
