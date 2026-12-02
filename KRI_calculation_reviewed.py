"""
Horizon Hotels Group: KRI cancellation-threshold analysis worker.

Receives predictions and actual outcomes from the Pipeline Manager.
Calculates cancellation errors across approved thresholds.
Does not independently load, train, print, or export datasets.
"""




import pandas as pd



class KRICalculation:
    """Calculate cancellation prediction errors at different thresholds."""

    THRESHOLDS = [0.30, 0.35, 0.40, 0.45, 0.50,
                   0.55, 0.60, 0.65, 0.70]

    TARGET = "is_canceled"

    def run(self, test_data: pd.DataFrame, probabilities) -> pd.DataFrame:
        """Calculate threshold-based KRI results from supplied predictions."""

        if len(test_data) != len(probabilities):
            raise ValueError("Test data and probabilities have different lengths.")

        y_true = test_data[self.TARGET].to_numpy()
        probabilities = pd.Series(probabilities).to_numpy()

        results = []

        for threshold in self.THRESHOLDS:
            predictions = (probabilities >= threshold).astype(int)

            tn = int(((y_true == 0) & (predictions == 0)).sum())
            fp = int(((y_true == 0) & (predictions == 1)).sum())
            fn = int(((y_true == 1) & (predictions == 0)).sum())
            tp = int(((y_true == 1) & (predictions == 1)).sum())

            results.append({
                "Threshold": threshold,
                "TN": tn,
                "FP": fp,
                "FN": fn,
                "TP": tp,
                "Unexpected arrivals (FP)": fp,
                "Unexpected cancellations (FN)": fn,
                "Net error (FP - FN)": fp - fn
            })

        return pd.DataFrame(results)


