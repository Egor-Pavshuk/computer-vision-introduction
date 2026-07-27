import torch
from tqdm import tqdm

class Tester():
    def __init__(self, model, test_loader, criterion, device=torch.device("cpu")):
        self.model = model
        self.test_loader = test_loader
        self.criterion = criterion
        self.device = device

    def test(self):
        self.model.eval()
        test_loss = 0.0
        correct_predictions = 0
        total_predictions = 0
        test_loop = tqdm(self.test_loader, desc="Testing")

        with torch.no_grad():
            for images, masks in test_loop:
                images, masks = images.to(self.device), masks.to(self.device)

                outputs = self.model(images)
                loss = self.criterion(outputs, masks)

                test_loss += loss.item()

                predicted = torch.argmax(outputs, dim=1)
                correct_predictions += (predicted == masks).sum().item()
                total_predictions += masks.numel()

                test_loop.set_postfix(loss=loss.item())

        test_loss /= len(self.test_loader)
        test_accuracy = correct_predictions / total_predictions if total_predictions > 0 else 0
        print(f"Test Loss: {test_loss:.4f}")
        print(f"Test Accuracy: {test_accuracy:.4f}")

        return test_loss, test_accuracy
