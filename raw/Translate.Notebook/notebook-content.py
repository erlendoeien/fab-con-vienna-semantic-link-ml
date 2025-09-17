# Fabric notebook source

# METADATA ********************

# META {
# META   "kernel_info": {
# META     "name": "synapse_pyspark"
# META   }
# META }

# CELL ********************

# MAGIC %%configure
# MAGIC {
# MAGIC     "defaultLakehouse": {  
# MAGIC         "name": "Translated"
# MAGIC     }
# MAGIC }

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

%pip install semantic-link-labs -q

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

# Other imports
import sempy_labs
from sempy import fabric

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

#fabric.create_lakehouse("Translated")
raw_ws_id = fabric.resolve_workspace_id("SLDemo - Raw")
raw_lh_id = fabric.resolve_item_id("Raw", type="Lakehouse", workspace=raw_ws_id)
translated_lh_id = fabric.resolve_item_id("Translated", type="Lakehouse", workspace=raw_ws_id)
raw_lakehouse_path = sempy_labs.create_abfss_path(raw_ws_id, raw_lh_id)
translated_lakehouse_path = sempy_labs.create_abfss_path(raw_ws_id, translated_lh_id)
raw_lakehouse_path, translated_lakehouse_path

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

tables_to_translate = ["order_reviews"]
raw_tables_df = sempy_labs.lakehouse.get_lakehouse_tables(raw_lh_id, workspace=raw_ws_id)
shortcut_tables_df = raw_tables_df[~raw_tables_df["Table Name"].isin(tables_to_translate)]
translate_tables_df = raw_tables_df[raw_tables_df["Table Name"].isin(tables_to_translate)]
display(translate_tables_df)
display(shortcut_tables_df)

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

existing_shortcuts = sempy_labs.lakehouse.list_shortcuts(translated_lh_id, raw_ws_id)
not_already_shortcutted = shortcut_tables_df[~shortcut_tables_df["Table Name"].isin(existing_shortcuts["Shortcut Name"])]
for idx, table_row in not_already_shortcutted.iterrows():
    sempy_labs.lakehouse.create_shortcut_onelake(
        table_name = table_row["Table Name"], 
        source_lakehouse = table_row["Lakehouse Name"], 
        source_workspace = table_row["Workspace Name"], 
        destination_lakehouse = "Translated", 
        destination_workspace = table_row["Workspace Name"], 
    )

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

# Translate product category names which are missing from the translation
# Add missing categories
product_category_translations_df = spark.read.table("Raw.category_name")
missing_categories = spark.createDataFrame([("pc_gamer", "gaming_pc"), ("portateis_cozinha_e_preparadores_de_alimentos", "portable_kitchen_and_food_preperators")], ["product_category_name", "product_category_name_english"])
df_category_extended = product_category_translations_df.union(missing_categories)
df_category_extended.write.format("delta").mode("overwrite").saveAsTable("Translated.category_name")

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# MARKDOWN ********************

# # Translate using AI functions (PySpark)

# CELL ********************

from synapse.ml.spark.aifunc.DataFrameExtensions import AIFunctions
from synapse.ml.services.openai import OpenAIDefaults
import pyspark.sql.functions as F

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

kv_uri = ""
# CONFIG
AZURE_OPENAI_MODEL = "gpt-4.1-nano"
AZURE_OPENAI_ENDPOINT = notebookutils.credentials.getSecret(kv_uri, "azure-openai-endpoint")
AZURE_OPENAI_KEY = notebookutils.credentials.getSecret(kv_uri, "azure-openai-api-key")

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

defaults = OpenAIDefaults()
defaults.set_deployment_name(AZURE_OPENAI_MODEL)
defaults.set_subscription_key(AZURE_OPENAI_KEY)
defaults.set_URL(AZURE_OPENAI_ENDPOINT)
defaults.set_temperature(0.05)

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

columns_to_translate = {
    "order_reviews": 
        {
            "key": ["review_id", "order_id"],
            "columns": ["review_comment_title", "review_comment_message"]
        }
}

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

def blank_as_null(x):
    return F.when(F.trim(x) != "", F.col(x)).otherwise(None)

def translate_table_optimized(df, table_config):
    """
    Optimized translation function that processes all columns for a table efficiently.
    Uses caching and minimizes redundant operations.
    """
    key_cols = table_config["key"]
    columns_to_translate = table_config["columns"]
    
    # Step 1: Prepare base DataFrame with null handling for all columns at once
    # This avoids multiple withColumns operations
    null_handling_exprs = {col: blank_as_null(col) for col in columns_to_translate}
    base_df = df.withColumns(null_handling_exprs)
    
    # Step 2: Cache the base DataFrame to avoid recomputing null handling
    base_df = base_df.cache()
    base_df.count()  # Force caching
    
    print(f"Will translate columns: {columns_to_translate}")
    
    # Step 3: Process all columns in a single pass to minimize joins
    result_df = base_df
    
    # Create a list to store all translation DataFrames
    translation_dfs = []
    
    for col_to_translate in columns_to_translate:
        print(f"Processing column: {col_to_translate}")
        
        # Filter only rows that need translation for this column
        df_filtered = base_df.filter(F.col(col_to_translate).isNotNull())
        
        # Translate the column
        df_translated = df_filtered.ai.translate(
            to_lang="english", 
            input_col=col_to_translate, 
            output_col=f"{col_to_translate}_en"
        )
        
        # Select only the necessary columns for joining
        trans_cols = [*key_cols, f"{col_to_translate}_en", f"{col_to_translate}_translate_error"]
        translation_df = df_translated.select(trans_cols)
        
        # Cache the translation result to avoid recomputation
        translation_df = translation_df.cache()
        translation_df.count()  # Force caching
        
        translation_dfs.append((col_to_translate, translation_df))
    
    # Step 4: Join all translations at once to minimize join operations
    for col_name, trans_df in translation_dfs:
        result_df = result_df.join(trans_df, how="left", on=key_cols)
    
    # Step 5: Unpersist intermediate DataFrames to free memory
    base_df.unpersist()
    for _, trans_df in translation_dfs:
        trans_df.unpersist()
    
    return result_df

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

translated_tables = {}

# Process each table with the optimized approach
for idx, row in translate_tables_df.iterrows():
    table = row["Table Name"]
    location = row["Location"]
    
    trans_conf = columns_to_translate.get(table)
    if trans_conf is None or not trans_conf:
        print(f"⚠️ Missing configuration for {table}")
        continue
    
    print(f"Processing table: {table}")
    
    # Read the table once
    df = spark.read.format("delta").load(location)
    
    # Use optimized translation function
    translated_df = translate_table_optimized(df, trans_conf)
    
    # Cache the final result
    translated_df = translated_df.cache()
    translated_df.count()  # Force caching
    
    translated_tables[table] = translated_df

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

for translated_table, df in translated_tables.items():
    print("Translating and saving", translated_table)
    df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"Translated.{translated_table}")

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

display(df)

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# MARKDOWN ********************

# ## Using pandas

# CELL ********************

# The pandas AI functions package requires OpenAI version 1.30 or later.
%pip install -q --force-reinstall openai==1.30 2>/dev/null

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

import numpy as np 
import pandas as pd 

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

from openai import AzureOpenAI

client = AzureOpenAI(
    api_key=AZURE_OPENAI_KEY,
    azure_endpoint=AZURE_OPENAI_ENDPOINT,
    api_version=aifunc.session.api_version, 
    max_retries=aifunc.session.max_retries,
)

aifunc.default_conf.model_deployment_name = AZURE_OPENAI_MODEL
aifunc.default_conf.embedding_deployment_name = AZURE_OPENAI_EMBEDDING
aifunc.default_conf.concurrency = 1000
aifunc.setup(client)  # Set the client for all functions

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

translated_tables = {}
def blank_as_null(x):
    return F.when(F.trim(x) != "", F.col(x)).otherwise(None)

for idx, row in translate_tables_df.iterrows():
    table = row["Table Name"]
    location = row["Location"]
    trans_conf = columns_to_translate.get(table, list())
    # Map empty strings to null to avoid translate calls
    trans_conf = columns_to_translate.get(table, list())
    rel_cols = trans_conf["columns"]
    df = spark.read.format("delta").load(location).withColumns({
        col: blank_as_null(col) for col in rel_cols
    })
    pdf = df.toPandas()

    print("Translating", rel_cols)
    for col_to_translate in rel_cols:
        pdf_filtered = pdf.dropna(subset=[col_to_translate]).head(100)#.filter(F.col(col_to_translate).isNotNull())
        pdf_filtered[f"{col_to_translate}_en"] = pdf[col_to_translate].ai.translate("english")

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

for translated_table, df in translated_tables.items():
    print("Translating and saving", translated_table)
    df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"Translated.{translated_table}")

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# MARKDOWN ********************

# # Translate using Azure AI Translator

# CELL ********************

AZURE_AI_TRANSLATOR_REGION = "<region>"
AZURE_AI_TRANSLATOR_ENDPOINT = "https://api.cognitive.microsofttranslator.com/" #notebookutils.credentials.getSecret(kv_uri, "azure-ai-services-endpoint")

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

from pyspark.sql import DataFrame, functions as F
from tqdm.notebook import tqdm
import time, uuid, requests

def batch_inputs(rows: list):
    """Batch messages to optimize API"""
    # Initialize variables
    sublists = []
    sublist = []
    sublist_char_count = 0

    # Iterate over each tuple in the list
    for tup in rows:
        # Unpack the tuple into id and string
        idx, string = tup
        # If adding the current string would exceed the limits
        if (sublist_char_count + len(string)) > 45_000 or len(sublist) == 900:
            # Add the current sublist to the list of sublists
            sublists.append(sublist)
            # Start a new sublist and character count
            sublist = [(idx, {"text": string})]
            sublist_char_count = len(string)
        else:
            # Add the current tuple to the current sublist and update the character count
            sublist.append((idx, {"text": string}))
            sublist_char_count += len(string)

    # Add the last sublist if it's not empty
    if sublist:
        sublists.append(sublist)

    return sublists

def _translate(texts_body: list, **kwargs):
    endpoint = AZURE_AI_TRANSLATOR_ENDPOINT + "/translate"
    headers = kwargs.pop("headers", {})
    headers['X-ClientTraceId'] =  str(uuid.uuid4())
    params = kwargs
    return requests.post(endpoint, json=texts_body, params=params, headers=headers)

def batch_translate(text_elements: list, **translate_kwargs)->list:
    """Contains an id and the text column"""
    idxs, texts = zip(*text_elements)
    
    try:

        # response = text_translator.translate(body = texts, **translate_kwargs)
        response = _translate(texts, **translate_kwargs) #text_translator.translate(body = texts, **translate_kwargs)
        response.raise_for_status()
        translations = response.json()
        tranlated_texts = [txt_obj["translations"][0]["text"] for txt_obj in translations]
        return list(zip(idxs, [text["text"] for text in texts], tranlated_texts))

    except requests.HTTPError as exception:
        print(exception)
        return None


def blank_as_null(x):
    return F.when(F.trim(x) != "", F.col(x)).otherwise(None)

def batch_translate_df(df, id_col:str, txt_col: str, **translate_kwargs) -> tuple:
    df_emtpy_as_null = df.withColumn(txt_col, blank_as_null(txt_col))
    txt_list = df.dropna(subset=[txt_col]).select(id_col, txt_col).distinct().collect()
    txt_batches = batch_inputs(txt_list)

    translated = []
    for idx, batch in tqdm(enumerate(txt_batches, start=1), desc="Batch translations", total=len(txt_batches)):
        # print("\tTranslated batch", idx, "out of", len(txt_batches))
        translated_batch = batch_translate(batch, **translate_kwargs)
        while translated_batch is None:
            time.sleep(30)
            print("\tRetry batch", idx)
            translated_batch = batch_translate(batch, **translate_kwargs)

        translated.append(translated_batch)
    return txt_batches, translated

def add_translation(df, batch_translations:list, id_col:str, txt_col:str) -> DataFrame:
    flattened_translations = [record for batch in batch_translations for record in batch]
    translated_df = spark.createDataFrame(flattened_translations, [id_col, txt_col, f"{txt_col}_{TO_LANGUAGE}"])
    return df.drop(txt_col).join(translated_df.alias("translated"),
                                on=id_col,
                                how="left"
                            )



# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

FROM_LANGUAGE = "pt"
TO_LANGUAGE = "en"
translate_kwargs = {
        "from" :FROM_LANGUAGE, 
        "to": [TO_LANGUAGE],
        "api-version": 3.0,
        "headers": {
            'Ocp-Apim-Subscription-Key': AZURE_OPENAI_KEY,
            'Ocp-Apim-Subscription-Region': AZURE_AI_TRANSLATOR_REGION,
            'Content-type': 'application/json',
        }
    }

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

translate_tables_df

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

df_reviews = spark.read.load(translate_tables_df["Location"].iloc[-1])
df_reviews

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

# Optimized translation using Azure AI Translator with proper caching
print("Starting optimized translation process...")

# Step 1: Prepare base DataFrame with null handling for both columns
base_df = df_reviews.withColumns({
    "review_comment_title": blank_as_null("review_comment_title"),
    "review_comment_message": blank_as_null("review_comment_message")
}).cache()
base_df.count()  # Force caching

# Step 2: Translate review titles
print("Translating review titles")
title_batches, title_translations = batch_translate_df(base_df, "review_id", "review_comment_title", **translate_kwargs)
title_translated_df = add_translation(base_df, title_translations, "review_id", "review_comment_title").cache()
title_translated_df.count()  # Force caching

# Step 3: Translate review messages using the cached title-translated DataFrame
print("Translating review messages")
message_batches, message_translations = batch_translate_df(title_translated_df, "review_id", "review_comment_message", **translate_kwargs)
message_translated_df = add_translation(title_translated_df, message_translations, "review_id", "review_comment_message").cache()
message_translated_df.count()  # Force caching

# Step 4: Write final result
message_translated_df.write.option("overwriteSchema", "true").mode("overwrite").saveAsTable("Translated.order_reviews")

# Step 5: Clean up cached DataFrames
base_df.unpersist()
title_translated_df.unpersist()
message_translated_df.unpersist()

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

num_title_translations = title_translated_df.withColumn("review_comment_title_en", blank_as_null("review_comment_title_en")).dropna(subset=["review_comment_title_en"]).count()
num_title_translations

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

num_message_translations = message_translated_df.withColumn("review_comment_message_en", blank_as_null("review_comment_message_en")).dropna(subset=["review_comment_message_en"]).count()
num_message_translations

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

def translate_table_batch_optimized(df, table_config, **translate_kwargs):
    """
    Highly optimized translation function that batches all columns together
    to minimize API calls and improve performance.
    """
    key_col = table_config["key"]
    columns_to_translate = table_config["columns"]
    
    print(f"Batch processing table with columns: {columns_to_translate}")
    
    # Step 1: Prepare base DataFrame with null handling for all columns
    null_handling_exprs = {col: blank_as_null(col) for col in columns_to_translate}
    base_df = df.withColumns(null_handling_exprs).cache()
    base_df.count()  # Force caching
    
    # Step 2: Collect all text that needs translation across all columns
    all_translations = {}
    
    for col_to_translate in columns_to_translate:
        print(f"Collecting data for column: {col_to_translate}")
        
        # Get all non-null values for this column
        col_data = base_df.filter(F.col(col_to_translate).isNotNull()) \
                          .select(key_col, col_to_translate) \
                          .distinct() \
                          .collect()
        
        # Store the data for batch processing
        all_translations[col_to_translate] = col_data
    
    # Step 3: Batch translate all columns at once
    print("Starting batch translation for all columns...")
    
    # Process each column's translations
    for col_to_translate, col_data in all_translations.items():
        if not col_data:
            print(f"No data to translate for column: {col_to_translate}")
            continue
            
        print(f"Translating {len(col_data)} rows for column: {col_to_translate}")
        
        # Use the existing batch translation function
        batches, translations = batch_translate_df(
            spark.createDataFrame(col_data, [key_col, col_to_translate]),
            key_col, 
            col_to_translate, 
            **translate_kwargs
        )
        
        # Add translations to the base DataFrame
        base_df = add_translation(base_df, translations, key_col, col_to_translate)
        
        # Cache intermediate results to avoid recomputation
        base_df = base_df.cache()
        base_df.count()  # Force caching
    
    # Step 4: Clean up
    base_df.unpersist()
    
    return base_df

# Alternative processing loop using batch optimization
# Uncomment the following lines to use the batch-optimized approach instead
# 
# for idx, row in translate_tables_df.iterrows():
#     table = row["Table Name"]
#     location = row["Location"]
#     
#     trans_conf = columns_to_translate.get(table)
#     if trans_conf is None or not trans_conf:
#         print(f"⚠️ Missing configuration for {table}")
#         continue
#     
#     print(f"Processing table: {table}")
#     
#     # Read the table once
#     df = spark.read.format("delta").load(location)
#     
#     # Use batch-optimized translation function
#     translated_df = translate_table_batch_optimized(df, trans_conf, **translate_kwargs)
#     
#     # Cache the final result
#     translated_df = translated_df.cache()
#     translated_df.count()  # Force caching
#     
#     translated_tables[table] = translated_df

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }
