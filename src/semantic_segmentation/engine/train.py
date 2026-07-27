import torch
from tqdm import tqdm
from pathlib import Path
from ..configs import BEST_MODEL_PATH, LOSS, CHECKPOINT_NAME
from .wandb import WandbTracker

class Trainer():
    def __init__(self, 
                model, 
                train_loader, 
                val_loader, 
                criterion, 
                optimizer, 
                tracker : WandbTracker, 
                device=torch.device("cpu"), 
                num_epochs=10
            ):
        
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        self.num_epochs = num_epochs
        self.tracker = tracker

    def train(self):
        save_dir = Path(BEST_MODEL_PATH)
        save_dir.mkdir(parents=True, exist_ok=True)

        train_losses = []
        val_losses = []
        train_accuracies = []
        val_accuracies = []
        best_val_loss = float("inf")

        for epoch in range(self.num_epochs):

            self.model.train()

            epoch_loss, train_acc = self.train_one_epoch(epoch)

            self.model.eval()

            val_loss, val_acc = self.evaluate_model(epoch)

            train_losses.append(epoch_loss)
            val_losses.append(val_loss)

            train_accuracies.append(train_acc)
            val_accuracies.append(val_acc)

            metrics = {
                "epoch": epoch + 1,
                "train/loss": epoch_loss,
                "val/loss": val_loss,
                "train/accuracy": train_acc,
                "val/accuracy": val_acc,
            }

            if self.tracker:
                self.tracker.log_metrics(metrics)
                self.log_image()

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                checkpoint = {
                    "epoch": epoch + 1,
                    "val_loss": val_loss,
                    CHECKPOINT_NAME: self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                }

                # Save the best model
                torch.save(checkpoint, save_dir / f"{LOSS}_checkpoint.pth")

            print(
                f"Epoch {epoch+1}/{self.num_epochs} | "
                f"Train Loss: {epoch_loss:.4f} | "
                f"Train Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val Acc: {val_acc:.4f}"
            )

        if self.tracker:
            self.tracker.finish()

        return {
            "train_losses": train_losses,
            "val_losses": val_losses,
            "train_accuracies": train_accuracies,
            "val_accuracies": val_accuracies,
        }


    def train_one_epoch(self, epoch):
        running_loss = 0.0
        loop = tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{self.num_epochs}")
        correct_predictions = 0
        total_predictions = 0

        for images, masks in loop:
            images, masks = images.to(self.device), masks.to(self.device)

            self.optimizer.zero_grad()

            outputs = self.model(images)
            loss = self.criterion(outputs, masks)

            loss.backward()
            self.optimizer.step()

            running_loss += loss.item()

            predicted = torch.argmax(outputs, dim=1)
            correct_predictions += (predicted == masks).sum().item()
            total_predictions += masks.numel()

            loop.set_postfix(loss=loss.item())

        epoch_loss = running_loss / len(self.train_loader)
        train_acc = correct_predictions / total_predictions if total_predictions > 0 else 0

        return epoch_loss, train_acc

    def evaluate_model(self, epoch):
        val_loss = 0.0
        eval_loop = tqdm(self.val_loader, desc=f"Evaluating Epoch {epoch+1}/{self.num_epochs}")
        correct_predictions = 0
        total_predictions = 0

        with torch.no_grad():
            for images, masks in eval_loop:
                images, masks = images.to(self.device), masks.to(self.device)

                outputs = self.model(images)
                loss = self.criterion(outputs, masks)

                val_loss += loss.item()

                predicted = torch.argmax(outputs, dim=1)
                correct_predictions += (predicted == masks).sum().item()
                total_predictions += masks.numel()

                eval_loop.set_postfix(loss=loss.item())

        val_loss /= len(self.val_loader)
        val_acc = correct_predictions / total_predictions if total_predictions > 0 else 0

        return val_loss, val_acc

    def log_image(self):
        self.model.eval()

        with torch.no_grad():
            images, masks = next(iter(self.val_loader))
            images, masks = images.to(self.device), masks.to(self.device)

            outputs = self.model(images)
            predictions = torch.argmax(
                outputs,
                dim=1
            )

        image = images[0]
        image = image.detach().cpu()
        image = image.permute(
            1, 2, 0
        ).numpy()
        prediction = predictions[0]
        prediction = prediction.detach().cpu()
        mask = masks[0]
        mask = mask.detach().cpu()

        self.tracker.log_images(image, prediction, mask)
