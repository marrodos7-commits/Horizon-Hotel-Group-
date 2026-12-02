# Horizon Hotel Group — ML Overbooking Prediction Model

This project develops a machine-learning pipeline to analyse hotel booking data, identify booking patterns and cancellation risks, and support overbooking decisions. It combines data preparation, exploratory analysis, customer segmentation, cancellation prediction, risk analysis, and overbooking estimates.

## Project Structure

The repository contains the following main components:

- **`horizon_pipeline_manager_GUI.py`** — The central entry point for running the pipeline through a graphical interface.
- **`hotel_etl_cleaned.py`** — Prepares and cleans the original hotel booking data.
- **`horizon_hotel_exploratory_statistics...`** — Produces exploratory statistics and summary outputs.
- **`horizon_kmeans_refactored.py`** — Performs K-means segmentation of bookings.
- **`horizon_randomforest_refactored...`** — Trains the Random Forest cancellation prediction model.
- **`KRI_calculation_reviewed.py`** — Calculates key risk indicators.
- **Overbooking module** — Uses prediction results to produce overbooking summaries.
- **`dashboard horizon group hotels.pbix`** — An example Power BI dashboard, including a page demonstrating hotel overbooking predictions.

## Pipeline Manager

The Pipeline Manager coordinates the individual modules and provides a single interface for running them.

It supports running modules individually or executing the full pipeline. When a module is run individually, the manager checks for the required upstream results and uses available Parquet caches where appropriate. This avoids unnecessary recalculation.

A full pipeline run performs fresh calculations in sequence and overwrites the relevant caches:

1. ETL and data cleaning
2. Exploratory data analysis
3. K-means booking segmentation
4. Random Forest cancellation prediction
5. Key risk indicator analysis
6. Overbooking analysis

The manager also handles the export of results for downstream analysis and visualization.

## Model Workflow

The cleaned booking data is analysed and segmented using K-means. A Random Forest model then estimates cancellation probabilities for bookings. These predictions are passed to the overbooking analysis, which produces summaries intended to help evaluate potential overbooking by hotel and reservation date.

## Outputs and Power BI

The pipeline generates CSV outputs for analysis and visualization in Power BI. The repository includes a **Power BI example dashboard** that demonstrates how prediction results can be presented, particularly through the *Pune City Hotel overbooking analysis* page.

The dashboard is an example of how the model outputs can support interpretation and operational decision-making; it is not itself the prediction model.

## Running the Project

Run `horizon_pipeline_manager_GUI.py` and use the interface to execute individual modules or the full pipeline. Ensure the required Python dependencies and input data are available before running.

The full pipeline should be run when fresh results are required. Individual modules can be run when their required upstream outputs are already available.
