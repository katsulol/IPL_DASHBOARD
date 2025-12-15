import pandas as pd
import numpy as np
import os
import joblib
from xgboost import XGBRegressor, XGBClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_pinball_loss, roc_auc_score, brier_score_loss, classification_report
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

MODEL_DIR = 'data/models'

class IPLPredictor:
    def __init__(self):
        self.survival_model = {} # q15, q50, q85 for balls_faced
        self.scoring_model = None # predicts strike_rate
        self.impact_models = {} # 15+, 30+, 50+
        self.feature_cols = []
        
    def create_features(self, df):
        """
        Create Research-Grade V3 Features.
        """
        print("Feature Engineering V3 (Research-Grade)...")
        
        # Ensure sorted
        df = df.sort_values(['player_name', 'date'])
        
        grouped = df.groupby('player_name')
        
        # --- 1. Opportunity & Volatility ---
        # Volatility: Std Dev of batting position (Last 10)
        df['pos_std_10'] = grouped['batting_position'].shift(1).rolling(10, min_periods=3).std().fillna(0)
        
        # Opener Frequency
        df['is_opener'] = (df['batting_position'] <= 2).astype(int)
        df['opener_freq'] = grouped['is_opener'].shift(1).expanding().mean().fillna(0)
        
        # --- 2. Advanced Intent (Pressure-Weighted) ---
        # Rolling aggregates for phase-wise stats
        roll_5 = grouped.shift(1).rolling(5, min_periods=1)
        
        # Weighted Dot Rate
        # Weights: PP=0.8, Mid=1.0, Dth=1.3
        dots_pp = roll_5['dots_pp'].sum()
        dots_mid = roll_5['dots_mid'].sum()
        dots_dth = roll_5['dots_dth'].sum()
        total_balls = roll_5['balls_faced'].sum().replace(0, 1)
        
        weighted_dots = (dots_pp * 0.8) + (dots_mid * 1.0) + (dots_dth * 1.3)
        df['pressure_dot_pct'] = weighted_dots / total_balls
        
        # Standard metrics
        sum_runs = roll_5['runs_scored'].sum()
        df['strike_rate_5'] = (sum_runs / total_balls) * 100
        df['avg_balls_10'] = grouped['balls_faced'].shift(1).rolling(10, min_periods=1).mean().fillna(0)
        
        # --- 3. Context Features ---
        # Is Chasing?
        # Logic: If Team == TossWinner and Decision = Field -> Chasing
        # OR If Team != TossWinner and Decision = Bat -> Chasing
        df['is_chasing'] = 0
        df.loc[(df['team'] == df['toss_winner']) & (df['toss_decision'] == 'field'), 'is_chasing'] = 1
        df.loc[(df['team'] != df['toss_winner']) & (df['toss_decision'] == 'bat'), 'is_chasing'] = 1
        
        # --- 4. Opponent Bowling Quality (Complex) ---
        # Calculate Team Bowling Economy per match
        # Filter for bowlers to get team-level stats
        mask_bowlers = (df['balls_bowled'] > 0)
        team_match_stats = df[mask_bowlers].groupby(['match_id', 'team']).agg({
             'runs_conceded': 'sum',
             'balls_bowled': 'sum'
        }).reset_index()
        
        team_match_stats['match_econ'] = (team_match_stats['runs_conceded'] / team_match_stats['balls_bowled']) * 6
        
        # Calculate Rolling 5-match avg economy for each team
        team_match_stats = team_match_stats.sort_values('match_id') # simplistic sort, ideally date
        team_stats_grp = team_match_stats.groupby('team')['match_econ']
        team_match_stats['opp_recent_econ'] = team_stats_grp.rolling(5, min_periods=1).mean().reset_index(0, drop=True)
        
        # Join back to main df on (match_id, opponent)
        # We need the opponent's recent economy
        team_match_stats_lookup = team_match_stats[['match_id', 'team', 'opp_recent_econ']].rename(
            columns={'team': 'opponent', 'opp_recent_econ': 'opp_bowling_quality'}
        )
        
        df = df.merge(team_match_stats_lookup, on=['match_id', 'opponent'], how='left')
        df['opp_bowling_quality'] = df['opp_bowling_quality'].fillna(8.5) # Default to avg economy
        
        # --- 5. Robustness & Form ---
        # CV Runs
        roll_15 = grouped['runs_scored'].shift(1).rolling(15, min_periods=5)
        df['cv_runs'] = roll_15.std() / roll_15.mean().replace(0, 1)
        df['cv_runs'] = df['cv_runs'].fillna(1.0)
        
        # --- 6. Targets for V3 ---
        df['target_balls'] = df['balls_faced']
        df['target_runs'] = df['runs_scored'] # Needed for eval
        df['target_sr'] = (df['runs_scored'] / df['balls_faced']).fillna(0) # Runs per ball
        
        # Impact Targets
        df['target_15'] = (df['runs_scored'] >= 15).astype(int)
        df['target_30'] = (df['runs_scored'] >= 30).astype(int)
        df['target_50'] = (df['runs_scored'] >= 50).astype(int)
        
        # --- 7. Final Clean ---
        feature_cols = [
            'pos_std_10', 'pressure_dot_pct', 'opp_bowling_quality',
            'is_chasing', 'cv_runs',
            'opener_freq', 'avg_balls_10', 'strike_rate_5'
        ]
        
        df[feature_cols] = df[feature_cols].fillna(0)
        self.feature_cols = feature_cols
        
        return df

    def train(self, data_path='data/player_match_details.csv'):
        print("Loading data...")
        df = pd.read_csv(data_path)
        df['date'] = pd.to_datetime(df['date'])
        
        df = self.create_features(df)
        
        # Time-Based Split
        seasons = sorted(df['season'].unique())
        test_season = seasons[-1]
        print(f"Training V3 Pipeline on seasons: {seasons[:-1]}")
        
        train_df = df[df['season'] != test_season]
        test_df = df[df['season'] == test_season]
        
        X_train = train_df[self.feature_cols]
        X_test = test_df[self.feature_cols]
        
        # --- Stage 1: Survival Model (Balls Faced) ---
        print("\n[Stage 1] Training Survival Models (Balls Faced Quantiles)...")
        quantiles = [0.15, 0.50, 0.85]
        for q in quantiles:
            model = XGBRegressor(
                objective='reg:quantileerror', quantile_alpha=q,
                n_estimators=300, learning_rate=0.03, max_depth=4, n_jobs=1
            )
            model.fit(X_train, train_df['target_balls'])
            self.survival_model[f'q{int(q*100)}'] = model
            
        # Verify Survival Calibration
        pred_balls = self.survival_model['q50'].predict(X_test)
        mae_balls = np.mean(np.abs(test_df['target_balls'] - pred_balls))
        print(f"  -> Survival MAE: {mae_balls:.2f} balls")

        # --- Stage 2: Conditional Scoring Model (Strike Rate) ---
        print("\n[Stage 2] Training Conditional Scoring Model (Strike Rate)...")
        # Filter training data: Only train on instances where player actually batted > 0 balls
        mask_batted = train_df['target_balls'] > 0
        self.scoring_model = XGBRegressor(
            objective='reg:squarederror', 
            n_estimators=300, learning_rate=0.03, max_depth=4, n_jobs=1
        )
        self.scoring_model.fit(X_train[mask_batted], train_df.loc[mask_batted, 'target_sr'])
        
        # --- Stage 3: Impact Curves ---
        print("\n[Stage 3] Training Multi-Threshold Impact Classifiers...")
        for t in [15, 30, 50]:
            print(f"  -> Training {t}+ Runs Classifier...")
            clf = XGBClassifier(
                n_estimators=200, learning_rate=0.05, max_depth=3,
                eval_metric='logloss', n_jobs=1
            )
            clf.fit(X_train, train_df[f'target_{t}'])
            self.impact_models[f'impact_{t}'] = clf
            
            auc = roc_auc_score(test_df[f'target_{t}'], clf.predict_proba(X_test)[:, 1])
            print(f"     AUC ({t}+): {auc:.3f}")

        # --- Final Evaluation (Pinball Loss) ---
        # Combined Prediction: Balls(Q50) * SR
        pred_sr = self.scoring_model.predict(X_test)
        pred_runs = pred_balls * pred_sr # Target SR is runs/ball
        
        from sklearn.metrics import mean_absolute_error
        mae_runs = mean_absolute_error(test_df['target_runs'], pred_runs)
        print(f"\n[Evaluation] Combined Model MAE: {mae_runs:.2f} runs")
        
        self.save_models()

    def save_models(self):
        os.makedirs(MODEL_DIR, exist_ok=True)
        joblib.dump(self.survival_model, os.path.join(MODEL_DIR, 'survival_quantiles.pkl'))
        joblib.dump(self.scoring_model, os.path.join(MODEL_DIR, 'scoring_model.pkl'))
        joblib.dump(self.impact_models, os.path.join(MODEL_DIR, 'impact_models.pkl'))
        joblib.dump(self.feature_cols, os.path.join(MODEL_DIR, 'features_v3.pkl'))
        print(f"Models saved to {MODEL_DIR}")
        
    def load_models(self):
        try:
            self.survival_model = joblib.load(os.path.join(MODEL_DIR, 'survival_quantiles.pkl'))
            self.scoring_model = joblib.load(os.path.join(MODEL_DIR, 'scoring_model.pkl'))
            self.impact_models = joblib.load(os.path.join(MODEL_DIR, 'impact_models.pkl'))
            self.feature_cols = joblib.load(os.path.join(MODEL_DIR, 'features_v3.pkl'))
            return True
        except:
            return False

    def predict(self, player_stats_dict):
        if not self.survival_model:
            if not self.load_models(): return None
        
        # Fill missing
        row = {col: player_stats_dict.get(col, 0) for col in self.feature_cols}
        X = pd.DataFrame([row])
        
        # Survival (Balls)
        balls_low = max(0, self.survival_model['q15'].predict(X)[0])
        balls_med = max(0, self.survival_model['q50'].predict(X)[0])
        balls_high = max(0, self.survival_model['q85'].predict(X)[0])
        
        # Scoring (SR)
        pred_sr = max(0, self.scoring_model.predict(X)[0]) # Runs per ball
        
        # Combine
        runs_low = balls_low * pred_sr
        runs_med = balls_med * pred_sr
        runs_high = balls_high * pred_sr
        
        # Impact Curve
        probs = {
            'prob_15': self.impact_models['impact_15'].predict_proba(X)[0, 1],
            'prob_30': self.impact_models['impact_30'].predict_proba(X)[0, 1],
            'prob_50': self.impact_models['impact_50'].predict_proba(X)[0, 1]
        }
        
        return {
            'runs_low': runs_low, 'runs_median': runs_med, 'runs_high': runs_high,
            'impact_probs': probs,
            'forecast_balls': balls_med,
            'forecast_sr': pred_sr * 100
        }

    def get_player_recent_stats(self, player_name, history_df, venue=None, opponent=None):
        # Master Improvement V3 Feature Extraction for Inference
        player_df = history_df[history_df['player_name'] == player_name].sort_values('date')
        if player_df.empty: return {}
        
        st = {}
        grouped = player_df # Single player df
        
        last_10 = player_df.tail(10)
        last_5 = player_df.tail(5)

        # 1. Volatility
        st['pos_std_10'] = last_10['batting_position'].std() if len(last_10) > 2 else 0
        
        # 2. Pressure Dot
        dots_pp = last_5['dots_pp'].sum()
        dots_mid = last_5['dots_mid'].sum()
        dots_dth = last_5['dots_dth'].sum()
        total_balls = last_5['balls_faced'].sum()
        if total_balls == 0: total_balls = 1
        st['pressure_dot_pct'] = ((dots_pp * 0.8) + (dots_mid * 1.0) + (dots_dth * 1.3)) / total_balls

        # 3. Context & Opponent (Hard to infer in get_stats without loading match data context)
        # We need external lookup for Opponent Bowling Quality
        # For inference, simplified: use 8.5 (avg) or ideally pass match-level context
        st['opp_bowling_quality'] = 8.5 # Placeholder for live inference, or 8.0 if opponent known
        
        st['is_chasing'] = 0 # Placeholder, UI should pass this
        
        # 4. Standard
        st['strike_rate_5'] = (last_5['runs_scored'].sum() / total_balls) * 100
        st['avg_balls_10'] = last_10['balls_faced'].mean()
        
        roll_15 = player_df.tail(15)['runs_scored']
        st['cv_runs'] = roll_15.std() / (roll_15.mean() + 1e-9)
        st['opener_freq'] = (player_df['batting_position'] <= 2).mean()

        return st
        
if __name__ == "__main__":
    predictor = IPLPredictor()
    predictor.train()
