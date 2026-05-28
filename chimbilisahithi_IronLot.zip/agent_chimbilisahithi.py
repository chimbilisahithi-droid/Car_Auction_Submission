import os
import joblib
import pandas as pd
import numpy as np
import warnings


class LiveAuctionAgent:
    def __init__(self):
        # Budget and asset tracking initializations
        self.bankroll = 500000.0
        self.predicted_value = 0.0

        # State tracking metrics for the mathematical sequence loop
        self.round_counter = 0

        # Deterministic Sequence Design Hyperparameters
        # Aggression velocity index (controls initial jump steps)
        self.alpha = 0.45
        self.gamma = 0.06       # Step-size exponential decay rate across rounds
        self.lambda_0 = 1200.0  # Baseline target profit margin shield ($)
        self.beta = 0.000008    # Capital liquidity preservation factor

        # Robust cross-platform path resolution for model loading
        base_path = os.path.dirname(os.path.abspath(__file__))
        self.model_path = os.path.join(base_path, 'model_chimbilisahithi.pkl')

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if not os.path.exists(self.model_path):
                raise FileNotFoundError(f"Missing file: {self.model_path}")

            # Loads instantly; completely isolated from external custom notebook functions
            self.model = joblib.load(self.model_path)

        print("[AGENT BOOT] LiveAuctionAgent for chimbilisahithi is online and mathematically synchronized.")

    def analyze_item(self, item_features: dict):
        """
        Invoked once when a new vehicle asset arrives on the auction block.
        Resets round-state clocks and executes Phase 5 feature transformations.
        """
        try:
            # Fresh vehicle detected: Reset tracking counter to baseline
            self.round_counter = 0

            # Map item feature dictionary directly to standard pandas DataFrame row
            df = pd.DataFrame([item_features])

            # 1. Pipeline Defenses: Strip text variations and explicitly cast strings
            for col in df.select_dtypes(include=['object']).columns:
                df[col] = df[col].astype(str).str.strip().str.lower()
                df[col] = df[col].replace(
                    {'nan': np.nan, 'none': np.nan, '': np.nan})

            # 2. Local Replication of Phase 5 Feature Engineering Engine
            luxury_brands = {'bmw', 'mercedes-benz', 'lexus',
                             'audi', 'porsche', 'infiniti', 'land rover', 'jaguar'}
            outperforming_segments = {
                ('manual', 'coupe'), ('manual', 'convertible'),
                ('automatic', 'suv'), ('automatic', 'crew cab')
            }

            year = pd.to_numeric(
                df.get('year', pd.Series([np.nan])), errors='coerce')
            odo = pd.to_numeric(
                df.get('odometer', pd.Series([np.nan])), errors='coerce')
            cond = pd.to_numeric(
                df.get('condition', pd.Series([np.nan])), errors='coerce')

            df['vehicle_age'] = 2026 - year
            df['miles_per_year'] = odo / (df['vehicle_age'] + 1)
            df['age_condition_ratio'] = cond / (df['vehicle_age'] + 1)
            df['is_luxury'] = df.get('make', pd.Series([''])).apply(
                lambda x: 1 if str(x) in luxury_brands else 0)
            df['is_high_mileage'] = (odo >= 100000).astype(int)

            trans = df.get('transmission', pd.Series(['']))
            body = df.get('body', pd.Series(['']))
            df['segment_outperformer'] = [
                1 if (str(t), str(b)) in outperforming_segments else 0
                for t, b in zip(trans, body)
            ]

            # 3. Model Inference Execution via serialized Phase 6 pipeline wrapper
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                prediction = self.model.predict(df)

            self.predicted_value = float(prediction[0])

        except Exception as e:
            # Bulletproof Fallback Protocol to prevent any Arena crashing
            print(f"[ARENA EVAL FAILURE] Fallback triggered: {str(e)}")
            self.predicted_value = 0.0

    def place_bid(self, current_highest_bid: float) -> float:
        """
        Invoked iteratively by the simulation engine as prices change.
        Calculates bids via a 100% deterministic, state-dependent sequence.
        """
        # Increment sequential loop counter for each live counter-bid evaluation
        self.round_counter += 1

        # Assign short-hand variables mirroring mathematical report notation
        V = self.predicted_value
        B = self.bankroll
        H = float(current_highest_bid)
        t = self.round_counter

        # Boundary Enforcement: Fold immediately if current price crosses valuation thresholds
        if H >= V or V <= 0:
            return 0.0

        # =====================================================================
        # DETERMINISTIC MATHEMATICAL SEQUENCE INFERENCE ENGINE
        # =====================================================================
        # Component A: Dynamic Step Increment with exponential time decay
        delta_t = self.alpha * (V - H) * np.exp(-self.gamma * t)

        # Component B: Temporal Margin Compression over extended iterations
        lambda_t = self.lambda_0 * (1.0 / (1.0 + np.log(t)))

        # Component C: Capital Liquidity Preservation Scale based on bankroll runway
        phi_B = 1.0 - np.exp(-self.beta * B)

        # Compute targeted sequence bid and safety margin ceiling thresholds
        deterministic_target_bid = H + delta_t
        valuation_safety_ceiling = V - (lambda_t * phi_B)

        # Intersect vectors: Take minimum boundary path to secure a definitive profit cushion
        my_next_bid = min(deterministic_target_bid, valuation_safety_ceiling)

        # Operational Budget Guardrails check
        if my_next_bid <= H or my_next_bid > B:
            return 0.0  # Securely fold rather than triggering bankroll overdrafts

        return float(round(my_next_bid, 2))

    def auction_result(self, won, winning_bid, actual_price, current_bankroll):
        """Synchronizes internal agent capital arrays with live market conditions."""
        self.bankroll = float(current_bankroll)
