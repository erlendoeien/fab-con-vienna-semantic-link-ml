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

# # Creating product segments for broader product analysis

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

import pyspark.sql.functions as F
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from synapse.ml.services.openai import OpenAIEmbedding
import mlflow
mlflow.autolog(disable=True)

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# MARKDOWN ********************

# ![image-alt-text](https://images.ctfassets.net/k07f0awoib97/2n4uIQh2bAX7fRmx4AGzyY/a1bc6fa1e2d14ff247716b5f589a2099/Screen_Recording_2023-06-03_at_4.52.54_PM.gif)

# CELL ********************

from sempy import fabric
gold_lh = notebookutils.lakehouse.get("Gold", workspaceId=fabric.resolve_workspace_id("SLDemo - BI"))

df = spark.read.load(f"{gold_lh.properties['abfsPath']}/Tables/Products")
df = df
display(df)

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

kv_uri = ""

# CONFIG
AZURE_OPENAI_EMBEDDING = "text-embedding-3-small"
AZURE_OPENAI_MODEL = "gpt-4.1-nano"
AZURE_OPENAI_SERVICE = notebookutils.credentials.getSecret(kv_uri, "azure-ai-services-endpoint")
AZURE_OPENAI_ENDPOINT = notebookutils.credentials.getSecret(kv_uri, "azure-openai-endpoint")
AZURE_OPENAI_KEY = notebookutils.credentials.getSecret(kv_uri, "azure-openai-api-key")

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# MARKDOWN ********************

# ### Embedding product categories

# CELL ********************

embedding = (
    OpenAIEmbedding()
    .setSubscriptionKey(AZURE_OPENAI_KEY)
    .setDeploymentName(AZURE_OPENAI_EMBEDDING)
    # Retrieve from Azure AI Services resource if deployed using AI Foundry
    # the actial service name, not the endpoint <service_name>.openai.azure.com/
    .setCustomServiceName(AZURE_OPENAI_SERVICE)
    .setTextCol("Category")
    .setErrorCol("error")
    .setOutputCol("embeddings")
    .setConcurrency(100)
)
categories_df = df.select("Category").distinct().dropna()
completed_df = embedding.transform(categories_df).cache()
display(completed_df)

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# MARKDOWN ********************

# ### Clustering product categories

# CELL ********************

from pyspark.ml.clustering import KMeans
from pyspark.ml import PipelineModel

# Trains a k-means model.
num_clusters = 18

kmeans = (
    KMeans()
    .setK(num_clusters)
    .setFeaturesCol("embeddings")
    # .setValuesCol("Category")
    .setDistanceMeasure("cosine")
    .setPredictionCol("cluster")
    .setSeed(42)
)

# Make predictions
kmeans_model = kmeans.fit(completed_df)
clusters_df = kmeans_model.transform(completed_df)
display(clusters_df)

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

# group to segments
clusters_grouped_df = (clusters_df
                        .groupby("cluster")
                        .agg(
                            F.collect_list("Category").alias("categories")
                        ).withColumn("categories_str", F.concat_ws(", ", "categories"))
                    )
display(clusters_grouped_df)

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# MARKDOWN ********************

# # Create fitting Segment names

# CELL ********************

# Setup for AI Functions
from synapse.ml.services.openai import OpenAIDefaults
from synapse.ml.spark.aifunc.DataFrameExtensions import AIFunctions
defaults = OpenAIDefaults()

defaults.set_deployment_name(AZURE_OPENAI_MODEL)
defaults.set_subscription_key(AZURE_OPENAI_KEY)
defaults.set_URL(AZURE_OPENAI_ENDPOINT)
defaults.set_temperature(0.4)

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

# Generate segment names 
PROMPT = """I will give you a list of two or more product categories. 
Your task is to come up with a suitable collective name that best represents all of the categories I give you. 
You should respond with only your suggestion. Include nothing else. 
Remember to only respond with your suggestion. Product categories = {categories_str}"""

segment_names_df = (
    clusters_grouped_df
        .ai
        .generate_response(
            prompt=PROMPT, 
            is_prompt_template=True, 
            output_col="product_segment", 
            error_col="product_segment_error")
        )
display(segment_names_df)

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# MARKDOWN ********************

# # End-to-end pipeline

# CELL ********************

from pyspark.ml import Pipeline, Transformer
from pyspark.sql import DataFrame

class ProductSegment(Transformer):
    """
    A custom Transformer which produces product segments name
    based on the product categories provided. 
    """

    def __init__(self, groupCol: str, valueCol: str, valueColPlural: str, outputCol: str):
        super(ProductSegment, self).__init__()
        self.groupCol = groupCol
        self.valueCol = valueCol
        self.valueColPlural = valueColPlural
        self.outputCol = outputCol

    def _transform(self, df: DataFrame) -> DataFrame:
        grouped_df = self._agg_to_list(df)
        return self._add_segment(grouped_df)
    
    def _agg_to_list(self, df: DataFrame) -> DataFrame:
        return (df
                    .groupby(self.groupCol)
                    .agg(
                        F.collect_list(self.valueCol).alias(self.valueColPlural)
                    ).withColumn(f"{self.valueColPlural}_str", F.concat_ws(", ", self.valueColPlural))
                )
    def _add_segment(self, df: DataFrame) -> DataFrame:
        PROMPT = f"""I will give you a list of two or more product categories. 
        Your task is to come up with a suitable collective name that best represents all of the categories I give you. 
        You should respond with only your suggestion. Include nothing else. 
        Remember to only respond with your suggestion. Product categories = {{{self.valueColPlural}_str}}"""
        return (df
                    .ai
                    .generate_response(prompt=PROMPT, 
                                        is_prompt_template=True, 
                                        output_col=self.outputCol, 
                                        error_col=f"{self.outputCol}_error")
                                    )

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

from pyspark.ml.clustering import KMeans
from synapse.ml.services.openai import OpenAIEmbedding
from sempy import fabric

# End-to-end pipeline
# gold_lh = notebookutils.lakehouse.get("Gold", workspaceId=fabric.resolve_workspace_id("SLDemo - BI"))
# df = spark.read.load(f"{gold_lh.properties['abfsPath']}/Tables/Products")
categories_df = df.select("Category").distinct().dropna()

# Embedding
embedding = (
    OpenAIEmbedding()
    .setSubscriptionKey(AZURE_OPENAI_KEY)
    .setDeploymentName(AZURE_OPENAI_EMBEDDING)
    .setCustomServiceName(AZURE_OPENAI_SERVICE)
    # .setDeploymentName("text-embedding-ada-002")
    .setTextCol("Category")
    .setErrorCol("error")
    .setOutputCol("embeddings")
)

# Trains a k-means model.
num_clusters = 18

kmeans = (
    KMeans()
    .setK(num_clusters)
    .setFeaturesCol("embeddings")
    .setDistanceMeasure("cosine")
    .setPredictionCol("cluster")
    .setSeed(42)
)

# Generating segments
product_segment_transformer = ProductSegment(
                    groupCol="cluster", 
                    valueCol="Category", 
                    valueColPlural="categories", 
                    outputCol="product_segment"
            )
# Fitting end-to-end pipeline (only for Estimators, i.e. not custom Transformer)
end_to_end_pipe = Pipeline(stages=[embedding, kmeans, product_segment_transformer])
fitted_pipeline = end_to_end_pipe.fit(categories_df)
fitted_pipeline

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

product_segments = fitted_pipeline.transform(categories_df)
product_segments.cache()
display(product_segments)

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

product_segments.select(F.explode("categories").alias("Category"), "product_segment").write.saveAsTable("ML.product_segments")

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }
