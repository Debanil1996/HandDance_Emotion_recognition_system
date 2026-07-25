"""Script to test model instantiation and forward passes."""
from __future__ import annotations
import sys
import argparse
import torch

from .model_factory import build_model, list_models

def test_single_model(model_name: str) -> None:
    print(f"\n--- Testing model: '{model_name}' ---")
    
    # 1. Define dummy data parameters
    batch_size = 16
    seq_len = 50
    input_dim = 8
    output_dim = 1
    
    # 2. Common kwargs that work across all 4 models
    kwargs = {
        "input_dim": input_dim,
        "hidden_dim": 64,
        "num_layers": 2, 
        "output_dim": output_dim,
        "dropout": 0.1,
    }
    
    try:
        # 3. Build the model dynamically
        print("Instantiating model...")
        model = build_model(model_name, **kwargs)
        print(f"Model loaded: {model.__class__.__name__}")
        
        # 4. Create dummy input tensor (batch, seq_len, input_dim)
        x = torch.randn(batch_size, seq_len, input_dim)
        print(f"Input shape:  {x.shape}")
        
        # 5. Forward pass
        y = model(x)
        print(f"Output shape: {y.shape}")
        
        # 6. Verify output shape
        expected_shape = (batch_size, output_dim)
        assert y.shape == expected_shape, f"Expected {expected_shape}, got {y.shape}"
        
        # Calculate total parameters
        total_params = sum(p.numel() for p in model.parameters())
        print(f"Total parameters: {total_params:,}")
        print(f"✅ Test PASSED for '{model_name}'!\n")
        
    except Exception as e:
        print(f"❌ Test FAILED for '{model_name}'.")
        print(f"Error: {e}\n")

def main():
    # Set up argument parsing for command line
    parser = argparse.ArgumentParser(description="Test sequence models forward pass.")
    parser.add_argument(
        "model_name", 
        type=str, 
        nargs="?",  # Makes the argument optional
        default="all", 
        help="Name of the model to test (e.g., 'cnn_lstm', 'lstm'). Defaults to 'all'."
    )
    
    args = parser.parse_args()
    requested_model = args.model_name.lower().strip()
    
    if requested_model == "all":
        print("No specific model provided. Testing all registered models...")
        for name in list_models():
            test_single_model(name)
    else:
        test_single_model(requested_model)

if __name__ == "__main__":
    main()
    
    
    
    """
    Testing Summary:
    --- Testing model: 'cnn_lstm' ---
Instantiating model...
Model loaded: CNNLSTMModelDeb
Input shape:  torch.Size([16, 50, 8])
Output shape: torch.Size([16, 1])
Total parameters: 73,825
✅ Test PASSED for 'cnn_lstm'!


--- Testing model: 'lstm' ---
Instantiating model...
Model loaded: LSTMModelDeb
Input shape:  torch.Size([16, 50, 8])
Output shape: torch.Size([16, 1])
Total parameters: 52,289
✅ Test PASSED for 'lstm'!

--- Testing model: 'gru' ---
Instantiating model...
Model loaded: GRUModelDeb
Input shape:  torch.Size([16, 50, 8])
Output shape: torch.Size([16, 1])
Total parameters: 39,233
✅ Test PASSED for 'gru'!

--- Testing model: 'transformer' ---
Instantiating model...
Model loaded: TransformerModelDeb
Input shape:  torch.Size([16, 50, 8])
Output shape: torch.Size([16, 1])
Total parameters: 100,609
✅ Test PASSED for 'transformer'!

    """