"""Horizon Hotels Group Pipeline Manager - simple Tkinter GUI."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
import threading
import traceback
import tkinter as tk
from tkinter import ttk, messagebox

import pandas as pd

# ============================================================
# CENTRAL PROJECT CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent
RAW_FILE = PROJECT_DIR / "horizon_hotel_original.csv"
MASTER_FILE = PROJECT_DIR / "horizon_group_hotel_cleaned_masterfile.csv"
CACHE_DIR = PROJECT_DIR / "cache"
OUTPUT_DIR = PROJECT_DIR / "outputs"
LOG_DIR = PROJECT_DIR / "logs"
ETL_CACHE_FILE = CACHE_DIR / "etl_master.parquet"
KMEANS_CACHE_FILE = CACHE_DIR / "kmeans_labelled.parquet"
RF_CACHE_FILE = CACHE_DIR / "randomforest_labelled.parquet"
EDA_SCRIPT = PROJECT_DIR / "horizon_hotel_exploratory_statistics.py"
KMEANS_SCRIPT = PROJECT_DIR / "horizon_kmeans_refactored.py"
RF_SCRIPT = PROJECT_DIR / "horizon_randomforest_refactored.py"
KRI_SCRIPT = PROJECT_DIR / "KRI_calculation_reviewed.py"
ETL_SCRIPT = PROJECT_DIR / "hotel_etl_cleaned.py"
OVERBOOKING_SCRIPT = PROJECT_DIR / "business_id_overbooking_example.py"

for folder in (CACHE_DIR, OUTPUT_DIR, LOG_DIR):
    folder.mkdir(parents=True, exist_ok=True)

MODULE_DEPENDENCIES = {
    "ETL": [],
    "EDA": ["ETL"],
    "KMEANS": ["ETL"],
    "RF": ["ETL"],
    "KRI": ["RF"],
    "OVERBOOKING": ["RF", "KMEANS"],
}

FULL_PIPELINE_ORDER = ["ETL", "EDA", "KMEANS", "RF", "KRI", "OVERBOOKING"]


def load_module(module_name, script_path):
    """Load a project script without executing its main() function."""
    if not script_path.exists():
        raise FileNotFoundError(f"Could not find required script: {script_path}")
    spec = spec_from_file_location(module_name, script_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module from {script_path}")
    module = module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


class EDAExporter:
    """Capture EDA tables and export them centrally."""

    FILES_BY_TITLE = {
        "TABLE 1. DATASET OVERVIEW": "eda_dataset_overview.csv",
        "TABLE 2. BOOKINGS BY HOTEL TYPE": "eda_bookings_by_hotel_type.csv",
        "AVAILABLE DATASET COLUMNS AND MISSING VALUES": "eda_column_inventory.csv",
        "TABLE 3. ARRIVAL DATE RANGE": "eda_arrival_date_range.csv",
        "TABLE 4. OVERALL DESCRIPTIVE STATISTICS": "eda_overall_descriptive_statistics.csv",
        "TABLE 5. BOOKINGS AND CANCELLATIONS BY HOTEL TYPE": "eda_cancellations_by_hotel_type.csv",
        "TABLE 6. BOOKING AND ADR STATISTICS BY MARKET SEGMENT": "eda_by_market_segment.csv",
        "TABLE 7. BOOKING STATISTICS BY CUSTOMER TYPE": "eda_by_customer_type.csv",
        "TABLE 8. BOOKING STATISTICS BY DEPOSIT TYPE": "eda_by_deposit_type.csv",
        "TABLE 9. BOOKING STATISTICS BY DISTRIBUTION CHANNEL": "eda_by_distribution_channel.csv",
        "TABLE 10. BOOKING STATISTICS BY LEAD-TIME GROUP": "eda_by_lead_time_group.csv",
        "TABLE 11. BOOKING STATISTICS BY SPECIAL REQUESTS": "eda_by_special_requests.csv",
        "TABLE 12A. BOOKING STATISTICS FOR CITY HOTELS": "eda_individual_city_hotels.csv",
        "TABLE 12B. BOOKING STATISTICS FOR RESORT HOTELS": "eda_individual_resort_hotels.csv",
        "TABLE 13. BOOKING AND CANCELLATION STATISTICS BY ARRIVAL MONTH": "eda_by_arrival_month.csv",
    }

    def __init__(self, module, output_dir):
        self.module = module
        self.output_dir = output_dir
        self.tables = {}

    def _capture(self, title, table):
        self.tables[title] = table.copy()

    def export(self, data):
        self.tables.clear()
        original_printer = self.module.print_table
        self.module.print_table = self._capture
        try:
            self.module.run_eda(data)
        finally:
            self.module.print_table = original_printer

        missing = set(self.FILES_BY_TITLE) - set(self.tables)
        if missing:
            raise RuntimeError(f"EDA tables were not captured: {sorted(missing)}")

        for title, filename in self.FILES_BY_TITLE.items():
            self.tables[title].to_csv(self.output_dir / filename, index=False, encoding="utf-8-sig")
        return f"EDA exported {len(self.FILES_BY_TITLE)} summary files."


class HorizonPipelineManager:
    """Coordinate analytical workers and maintain shared module results."""

    def __init__(self, status_callback):
        self.status_callback = status_callback
        self.etl_module = load_module("horizon_approved_etl", ETL_SCRIPT)
        self.eda_module = load_module("horizon_approved_eda", EDA_SCRIPT)
        self.kmeans_module = load_module("horizon_approved_kmeans", KMEANS_SCRIPT)
        self.rf_module = load_module("horizon_randomforest_refactored", RF_SCRIPT)
        self.kri_module = load_module("horizon_approved_kri", KRI_SCRIPT)
        self.overbooking_module = load_module("horizon_approved_overbooking", OVERBOOKING_SCRIPT)
        self.data = None
        self.kmeans_results = None
        self.rf_results = None
        self.kri_results = None
        self.overbooking_results = None
        self.force_recompute = False

    def report(self, message):
        self.status_callback(message)

    def run_etl_stage(self):
        if not self.force_recompute and ETL_CACHE_FILE.exists():
            self.report("Loading ETL data from cache...")
            self.data = pd.read_parquet(ETL_CACHE_FILE)
            self.report(f"ETL cache loaded ({len(self.data):,} rows).")
            return self.data

        self.report("Running ETL cleaning...")
        data, _summary = self.etl_module.run_etl(RAW_FILE, MASTER_FILE)
        self.data = data.copy()
        self.data["_pipeline_row_id"] = range(len(self.data))
        self.data.to_parquet(ETL_CACHE_FILE, index=False)
        self.report(f"ETL complete: {len(self.data):,} rows. Cache overwritten/created.")
        return self.data

    def execute_module(self, module):
        self.report(f"Running {module}...")

        if module == "ETL":
            self.run_etl_stage()

        elif module == "EDA":
            message = EDAExporter(self.eda_module, OUTPUT_DIR).export(self.data)
            self.report(message)

        elif module == "KMEANS":
            if not self.force_recompute and KMEANS_CACHE_FILE.exists():
                self.report("Loading K-means cache...")
                cached_data = pd.read_parquet(KMEANS_CACHE_FILE)
                self.kmeans_results = {"data": cached_data}
                self.data = cached_data
            else:
                self.report("Calculating K-means segmentation...")
                self.kmeans_results = self.kmeans_module.run_kmeans(self.data)
                self.data = self.kmeans_results["data"]
                self.data.to_parquet(KMEANS_CACHE_FILE, index=False)
                self.report("K-means complete. Cache overwritten/created.")

        elif module == "RF":
            if not self.force_recompute and RF_CACHE_FILE.exists():
                self.report("Loading Random Forest cache...")
                cached_data = pd.read_parquet(RF_CACHE_FILE)
                probabilities = cached_data.pop("cancellation_probability").to_numpy()
                self.rf_results = {"test_data": cached_data, "probabilities": probabilities}
            else:
                self.report("Training Random Forest...")
                analysis = self.rf_module.RandomForestCancellationAnalysis()
                self.rf_results = analysis.run(self.data)
                cached_data = self.rf_results["test_data"].copy()
                cached_data["cancellation_probability"] = self.rf_results["probabilities"]
                cached_data.to_parquet(RF_CACHE_FILE, index=False)
                self.report("Random Forest complete. Cache overwritten/created.")

        elif module == "KRI":
            self.kri_results = self.kri_module.KRICalculation().run(
                self.rf_results["test_data"], self.rf_results["probabilities"]
            )
            self.kri_results.to_csv(OUTPUT_DIR / "kri_threshold_analysis.csv", index=False, encoding="utf-8-sig")
            self.report("KRI analysis exported.")

        elif module == "OVERBOOKING":
            test_data = self.rf_results["test_data"].copy()
            probabilities = self.rf_results["probabilities"]
            if len(test_data) != len(probabilities):
                raise ValueError("RF test data and probabilities do not align.")

            business_mapping = self.kmeans_results["data"][
                ["_pipeline_row_id", "business_id"]
            ].drop_duplicates("_pipeline_row_id")

            predictions = test_data.copy()
            predictions["cancellation_probability"] = probabilities
            predictions["actual_canceled"] = predictions["is_canceled"]
            predictions["split"] = "test"

            if "business_id" not in predictions.columns:
                predictions = predictions.merge(
                    business_mapping,
                    on="_pipeline_row_id",
                    how="left",
                    validate="many_to_one"
                )

            if predictions["business_id"].isna().any():
                raise ValueError("Some bookings could not be matched to business IDs.")            

            self.overbooking_results = self.overbooking_module.run_overbooking(predictions)
            self.overbooking_results.to_csv(
                OUTPUT_DIR / "business_id_overbooking_summary.csv", index=False, encoding="utf-8-sig"
            )
            self.report("Overbooking summary exported.")

        else:
            raise ValueError(f"Unknown module: {module}")


class ExecutionEngine:
    """Resolve dependencies once per user-triggered run."""

    def __init__(self, dependencies, executor):
        self.dependencies = dependencies
        self.executor = executor
        self.completed = set()

    def reset(self):
        self.completed.clear()

    def resolve(self, module):
        if module in self.completed:
            return
        for dependency in self.dependencies[module]:
            self.resolve(dependency)
        self.executor(module)
        self.completed.add(module)


class PipelineGUI:
    """Simple GUI with module buttons, full-run button and execution feedback."""

    def __init__(self, root):
        self.root = root
        self.root.title("Horizon Hotels Group | Pipeline Manager")
        self.root.geometry("700x470")
        self.root.minsize(600, 400)

        self.status_var = tk.StringVar(value="Ready.")
        self.running = False
        self.manager = None
        self.engine = None

        self._build_ui()
        self._set_controls_enabled(True)

    def _build_ui(self):
        main_frame = ttk.Frame(self.root, padding=18)
        main_frame.pack(fill="both", expand=True)

        ttk.Label(main_frame, text="HORIZON PIPELINE MANAGER", font=("Segoe UI", 16, "bold")).pack(pady=(0, 6))
        ttk.Label(main_frame, text="Select a module or run the complete pipeline.").pack(pady=(0, 14))

        button_frame = ttk.Frame(main_frame)
        button_frame.pack(fill="x")

        modules = [
            ("ETL", "ETL"), ("EDA", "EDA"), ("K-MEANS", "KMEANS"),
            ("RANDOM FOREST", "RF"), ("KRI", "KRI"), ("OVERBOOKING", "OVERBOOKING"),
        ]
        for index, (label, module) in enumerate(modules):
            button = ttk.Button(button_frame, text=label, command=lambda m=module: self.start_run(m))
            button.grid(row=index // 2, column=index % 2, padx=6, pady=6, sticky="ew")
        button_frame.columnconfigure(0, weight=1)
        button_frame.columnconfigure(1, weight=1)

        self.full_button = ttk.Button(main_frame, text="RUN FULL PIPELINE (FROM SCRATCH)", command=self.start_full_pipeline)
        self.full_button.pack(fill="x", pady=(14, 8))

        ttk.Label(main_frame, text="Execution status:").pack(anchor="w", pady=(8, 3))
        self.status_box = tk.Text(main_frame, height=10, wrap="word", state="disabled")
        self.status_box.pack(fill="both", expand=True)

        self.progress = ttk.Progressbar(main_frame, mode="indeterminate")
        self.progress.pack(fill="x", pady=(8, 4))
        ttk.Label(main_frame, textvariable=self.status_var).pack(anchor="w")

        self.buttons = [child for child in button_frame.winfo_children()]

    def _set_controls_enabled(self, enabled):
        for button in getattr(self, "buttons", []):
            button.configure(state="normal" if enabled else "disabled")
        if hasattr(self, "full_button"):
            self.full_button.configure(state="normal" if enabled else "disabled")

    def _status(self, message):
        self.root.after(0, self._append_status, message)

    def _append_status(self, message):
        self.status_var.set(message)
        self.status_box.configure(state="normal")
        self.status_box.insert("end", message + "\n")
        self.status_box.see("end")
        self.status_box.configure(state="disabled")

    def _prepare_engine(self):
        if self.manager is None:
            self.manager = HorizonPipelineManager(self._status)
            self.engine = ExecutionEngine(MODULE_DEPENDENCIES, self.manager.execute_module)
        self.engine.reset()

    def start_run(self, module):
        self._launch(lambda: self._run_module(module), f"Starting {module}...")

    def _run_module(self, module):
        self._prepare_engine()
        self.manager.force_recompute = False
        self.engine.resolve(module)
        self._status(f"{module} completed successfully.")

    def start_full_pipeline(self):
        self._launch(self._run_full_pipeline, "Starting full pipeline...")

    def _run_full_pipeline(self):
        self._prepare_engine()
        self.manager.force_recompute = True
        self._status("Full pipeline: fresh calculations; caches will be overwritten.")
        for module in FULL_PIPELINE_ORDER:
            self.engine.resolve(module)
        self._status("FULL PIPELINE COMPLETED SUCCESSFULLY.")
        self.manager.force_recompute = False

    def _launch(self, task, starting_message):
        if self.running:
            return
        self.running = True
        self._set_controls_enabled(False)
        self.progress.start(10)
        self._append_status(starting_message)

        def worker():
            try:
                task()
            except Exception as exc:
                detail = traceback.format_exc()
                self._status(f"ERROR: {exc}")
                self._status(detail)
            finally:
                self.root.after(0, self._finish_run)

        threading.Thread(target=worker, daemon=True).start()

    def _finish_run(self):
        self.progress.stop()
        self.running = False
        self._set_controls_enabled(True)
        self.status_var.set("Ready for next selection.")


def main():
    root = tk.Tk()
    PipelineGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
