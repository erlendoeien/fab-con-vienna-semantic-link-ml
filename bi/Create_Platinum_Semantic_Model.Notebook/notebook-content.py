# Fabric notebook source

# METADATA ********************

# META {
# META   "kernel_info": {
# META     "name": "jupyter",
# META     "jupyter_kernel_name": "python3.11"
# META   },
# META   "dependencies": {}
# META }

# CELL ********************

%pip install semantic-link-labs -q

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "jupyter_python"
# META }

# CELL ********************

import sempy_labs

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "jupyter_python"
# META }

# CELL ********************

gold_semantic_model = "Sales & Leads"
platinum_semantic_model = "Sales & Leads - Enhanced"

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "jupyter_python"
# META }

# CELL ********************

sempy_labs.deploy_semantic_model(gold_semantic_model, target_dataset=platinum_semantic_model, refresh_target_dataset=False)

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "jupyter_python"
# META }

# CELL ********************

# optionally rebind existing reports to the new model if applicable
# sempy_labs.report.rebind_all(gold_semantic_model, new_dataset=platinum_semantic_model, dataset_workspace="SLDemo - BI")

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "jupyter_python"
# META }

# CELL ********************

# Create shortcuts to all of the gold-level tables
gold_tables = sempy_labs.lakehouse.get_lakehouse_tables("Gold")
ml_tables = sempy_labs.lakehouse.get_lakehouse_tables("ML", workspace="SLDemo - ML")
display(gold_tables)
display(ml_tables)

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "jupyter_python"
# META }

# CELL ********************

for idx, row in gold_tables.iterrows():
    if table["Table Name"] in ["MeasuresTable", "Time Intelligence"]:
        continue
    sempy_labs.lakehouse.create_shortcut_onelake(
            row["Table Name"], 
            source_lakehouse=row["Lakehouse Name"], 
            source_workspace=row["Workspace Name"],
            destination_lakehouse="Platinum"
    )

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "jupyter_python"
# META }

# CELL ********************

for idx, row in ml_tables.iterrows():
    if row["Table Name"] in ["MeasuresTable", "Time Intelligence"]:
        continue
    sempy_labs.lakehouse.create_shortcut_onelake(
            row["Table Name"], 
            source_lakehouse=row["Lakehouse Name"], 
            source_workspace=row["Workspace Name"],
            destination_lakehouse="Platinum"
    )

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "jupyter_python"
# META }
