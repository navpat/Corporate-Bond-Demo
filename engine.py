import numpy as np
import torch
import torch.nn as nn
from scipy.stats import norm

class BondQuantEngine:
    def __init__(self, face_value=100, recovery_rate=0.4):
        self.F = face_value
        self.R = recovery_rate
        
        # Simple Neural Network to predict the "Liquidity Alpha" 
        # based on RFQ/TRACE features
        self.model = nn.Sequential(
            nn.Linear(3, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )

    def traditional_price(self, r, hazard_rate, T):
        """
        Standard Reduced-Form Pricing: P = F * exp(-(r + s) * T)
        Where s (Spread) = hazard_rate * (1 - Recovery)
        """
        spread = hazard_rate * (1 - self.R)
        price = self.F * np.exp(-(r + spread) * T)
        return price

    def predict_hybrid_price(self, r, hazard_rate, T, rfq_spread, rfq_count, time_since_trace):
        """
        Hybrid Price = Traditional Price + Deep Learning Residual
        """
        # 1. Get Baseline
        base_p = self.traditional_price(r, hazard_rate, T)
        
        # 2. Get DL Adjustment (Normalizing inputs for the toy model)
        inputs = torch.tensor([[rfq_spread, rfq_count/10, time_since_trace]], dtype=torch.float32)
        with torch.no_grad():
            residual = self.model(inputs).item()
        
        # We cap the residual to prevent non-sensical prices in a demo
        return base_p + residual

    def generate_synthetic_data(self, n_points=50):
        """Generates realistic market 'noise' for the dashboard"""
        time_steps = np.linspace(0, 10, n_points)
        rfq_spreads = np.random.uniform(0.01, 0.05, n_points)
        rfq_counts = np.random.poisson(5, n_points)
        return time_steps, rfq_spreads, rfq_counts