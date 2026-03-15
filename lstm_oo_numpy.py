import numpy as np

class LSTMCell:
    def __init__(self, input_dim, hidden_dim):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        # Initialize weights and biases (matching the PDF)
        self.Wf = 0.5; self.Whf = 0.1; self.bf = 0
        self.Wi = 0.6; self.Whi = 0.2; self.bi = 0
        self.Wc = 0.7; self.Whc = 0.3; self.bc = 0
        self.Wo = 0.8; self.Who = 0.4; self.bo = 0
        
    def sigmoid(self, x):
        return 1 / (1 + np.exp(-x))
    
    def tanh(self, x):
        return np.tanh(x)
    
    def forward(self, x_t, h_prev, C_prev):
        # Forget Gate
        f_t = self.sigmoid(self.Wf * x_t + self.Whf * h_prev + self.bf)
        
        # Input Gate
        i_t = self.sigmoid(self.Wi * x_t + self.Whi * h_prev + self.bi)
        
        # Candidate Cell State
        C_tilde_t = self.tanh(self.Wc * x_t + self.Whc * h_prev + self.bc)
        
        # Cell State Update
        C_t = f_t * C_prev + i_t * C_tilde_t
        
        # Output Gate
        o_t = self.sigmoid(self.Wo * x_t + self.Who * h_prev + self.bo)
        
        # Hidden State Update
        h_t = o_t * self.tanh(C_t)
        
        return h_t, C_t, (f_t, i_t, C_tilde_t, o_t)

class LSTMModel:
    def __init__(self, input_dim, hidden_dim, output_dim):
        self.cell = LSTMCell(input_dim, hidden_dim)
        self.Wy = 4
        self.by = 0
        
    def predict(self, X):
        h_t = 0
        C_t = 0
        
        print(f"{'Step':<5} | {'Input':<5} | {'f_t':<6} | {'i_t':<6} | {'C_t':<6} | {'o_t':<6} | {'h_t':<6}")
        print("-" * 55)
        
        for t, x_t in enumerate(X):
            h_t, C_t, gates = self.cell.forward(x_t, h_t, C_t)
            f_t, i_t, C_tilde_t, o_t = gates
            print(f"{t+1:<5} | {x_t:<5} | {f_t:.3f} | {i_t:.3f} | {C_t:.3f} | {o_t:.3f} | {h_t:.3f}")
            
        y_hat = self.Wy * h_t + self.by
        return y_hat

# Main execution
if __name__ == "__main__":
    X = [1, 2, 3, 4]
    model = LSTMModel(input_dim=1, hidden_dim=1, output_dim=1)
    
    print("--- Object-Oriented LSTM Implementation (NumPy) ---")
    prediction = model.predict(X)
    print(f"\nFinal Prediction (y_hat): {prediction:.3f}")
