"""
LoRA fine-tuning script for reranker models.
"""

def train_reranker(config_path: str):
    """Fine-tune reranker model using LoRA."""
    pass


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="lora_config.yaml")
    args = parser.parse_args()
    train_reranker(args.config)
