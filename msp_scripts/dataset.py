
from pathlib import Path

from loguru import logger
from lydata import C
from lydata.accessor import LyDataFrame
import pandas as pd
import typer
import numpy as np

app = typer.Typer()

from msp_scripts.config import RAW_DATA_DIR, PROCESSED_DATA_DIR

def compile_icd_codes(list: list[int]) -> list[str]:
    """Compile a list of ICD codes from the given subsites"""
    icd_codes = []
    for i in list:
        base = f"C{i:02d}"
        icd_codes += [base] + [f"{base}.{j}" for j in range(10)]
    return icd_codes

@app.command()
def main(
    input_paths: list[Path],
    metrics_file: Path = RAW_DATA_DIR / "2021-usz-oropharynx-metrics.csv",
    output_path: Path = PROCESSED_DATA_DIR / "dataset.csv"
):
    """Combine multiple datasets and add metrics information, where applicable."""
    full_dataset: LyDataFrame = pd.DataFrame()
    for input_path in input_paths:
        dataset = pd.read_csv(input_path, header=[0, 1, 2])
        dataset = dataset.convert_dtypes()
        full_dataset = pd.concat([full_dataset, dataset], ignore_index=True)

        logger.info(f"Loaded dataset from {input_path = }")

    enhanced_dataset = full_dataset.ly.enhance()

    is_oropharynx = C("subsite").isin(compile_icd_codes([1, 9, 10]))
    filtered_dataset = enhanced_dataset.ly.query(query=is_oropharynx).copy()
    logger.info(f"Remaining {filtered_dataset.shape = }")

    # read in metrics file
    metrics = pd.read_csv(metrics_file, header=[0, 1, 2])

    id_col = ("patient", "core", "id")
    filtered_dataset[id_col] = filtered_dataset[id_col].astype(str)
    metrics[id_col] = metrics[id_col].astype(str)

    new_cols = metrics.columns.difference(filtered_dataset.columns)

    metrics_dataset = filtered_dataset.merge(
        metrics[[id_col] + list(new_cols)],
        on=[id_col],
        how="left",
        indicator=True,
    )

    # artifically add the surgical lateralised USZ patients to cohort 0
    metrics_dataset.loc[
        (metrics_dataset["tumor", "core", "extension"] == False)
        & (metrics_dataset["patient", "core", "neck_dissection"] == True)
        & (
            metrics_dataset["patient", "core", "institution"]
            == "University Hospital Zurich"
        ),
        ("tumor", "core", "dist_to_midline")] = -5
    
    # extract new laterality / extension from algorithm, where available
    # otherwise previous clinical information
    metrics_dataset["tumor", "core", "extension_clin"] = metrics_dataset["tumor", "core", "extension"].copy()

    # metrics_dataset["tumor", "core", "extension"] = np.where(
    #     metrics_dataset["tumor", "core", "extension_ct"].isna(),
    #     metrics_dataset["tumor", "core", "extension_clin"],
    #     metrics_dataset["tumor", "core", "extension_ct"])

    metrics_dataset["tumor", "core", "extension"] = metrics_dataset["tumor", "core", "extension_clin"].where(
        metrics_dataset["tumor", "core", "extension_ct"].isna(),
        metrics_dataset["tumor", "core", "extension_ct"]
    )

    metrics_dataset.to_csv(output_path, index=False)
    logger.info(f"Saved dataset to {output_path = }")


if __name__ == "__main__":
    app()
                                       

