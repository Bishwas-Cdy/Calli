"""
Logging utilities for training metrics and experiment tracking
"""
import csv
import json
from pathlib import Path
from datetime import datetime
import matplotlib.pyplot as plt
import pandas as pd


class MetricsLogger:
    """
    Logger for training metrics with CSV and plot generation
    """
    
    def __init__(self, log_dir: Path):
        """
        Args:
            log_dir: Directory to save logs
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        self.metrics_file = self.log_dir / "metrics.csv"
        self.config_file = self.log_dir / "config.json"
        self.metrics_history = []
        
        # Initialize CSV
        self._init_csv()
    
    def _init_csv(self):
        """Initialize CSV file with headers"""
        headers = ['epoch', 'train_loss', 'train_acc', 'val_loss', 'val_acc', 'learning_rate', 'timestamp']
        
        with open(self.metrics_file, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=headers)
            writer.writeheader()
    
    def log_epoch(self, epoch: int, train_loss: float, train_acc: float,
                  val_loss: float, val_acc: float, lr: float):
        """Log metrics for one epoch"""
        metrics = {
            'epoch': epoch,
            'train_loss': train_loss,
            'train_acc': train_acc,
            'val_loss': val_loss,
            'val_acc': val_acc,
            'learning_rate': lr,
            'timestamp': datetime.now().isoformat()
        }
        
        # Append to CSV
        with open(self.metrics_file, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=metrics.keys())
            writer.writerow(metrics)
        
        # Store in memory
        self.metrics_history.append(metrics)
    
    def save_config(self, config: dict):
        """Save training configuration"""
        with open(self.config_file, 'w') as f:
            json.dump(config, f, indent=4)
    
    def plot_training_curves(self, save_path: Path = None):
        """
        Plot and save training curves
        
        Args:
            save_path: Path to save plot (if None, saves to log_dir)
        """
        if not self.metrics_history:
            print("No metrics to plot")
            return
        
        df = pd.DataFrame(self.metrics_history)
        
        fig, axes = plt.subplots(2, 1, figsize=(12, 10))
        
        # Loss curves
        axes[0].plot(df['epoch'], df['train_loss'], label='Train Loss', marker='o', linewidth=2)
        axes[0].plot(df['epoch'], df['val_loss'], label='Val Loss', marker='s', linewidth=2)
        axes[0].set_xlabel('Epoch', fontsize=12)
        axes[0].set_ylabel('Loss', fontsize=12)
        axes[0].set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
        axes[0].legend(fontsize=11)
        axes[0].grid(alpha=0.3)
        
        # Accuracy curves
        axes[1].plot(df['epoch'], df['train_acc'], label='Train Accuracy', marker='o', linewidth=2)
        axes[1].plot(df['epoch'], df['val_acc'], label='Val Accuracy', marker='s', linewidth=2)
        axes[1].set_xlabel('Epoch', fontsize=12)
        axes[1].set_ylabel('Accuracy (%)', fontsize=12)
        axes[1].set_title('Training and Validation Accuracy', fontsize=14, fontweight='bold')
        axes[1].legend(fontsize=11)
        axes[1].grid(alpha=0.3)
        
        plt.tight_layout()
        
        if save_path is None:
            save_path = self.log_dir / "training_curves.png"
        
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f" Saved training curves to {save_path}")
    
    def save_summary(self, best_epoch: int, best_val_acc: float, total_epochs: int,
                    total_params: int, model_name: str):
        """Save training summary"""
        summary = {
            'model_name': model_name,
            'best_epoch': best_epoch,
            'best_val_acc': float(best_val_acc),
            'best_val_loss': float(self.metrics_history[best_epoch-1]['val_loss']) if best_epoch > 0 else None,
            'total_epochs': total_epochs,
            'total_params': int(total_params),
            'final_train_acc': float(self.metrics_history[-1]['train_acc']) if self.metrics_history else None,
            'final_val_acc': float(self.metrics_history[-1]['val_acc']) if self.metrics_history else None,
        }
        
        summary_path = self.log_dir / "summary.json"
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=4)
        
        return summary


def save_experiment_info(run_dir: Path, model_name: str, config: dict):
    """
    Save experiment information and configuration
    
    Args:
        run_dir: Run directory
        model_name: Name of the model
        config: Configuration dictionary
    """
    info = {
        'run_name': run_dir.name,
        'model_name': model_name,
        'timestamp': datetime.now().isoformat(),
        'config': config
    }
    
    info_path = run_dir / "experiment_info.json"
    with open(info_path, 'w') as f:
        json.dump(info, f, indent=4)
    
    return info_path
