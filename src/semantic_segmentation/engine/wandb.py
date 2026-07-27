import wandb
import os
from dotenv import load_dotenv

class WandbTracker():
    def __init__(self, project_name, run_name, config):
        load_dotenv()

        api_key = os.getenv(
            "WANDB_API_KEY"
        )

        if not api_key:
            raise ValueError(
                "WANDB_API_KEY is not set"
            )

        wandb.login(
            key=api_key
        )

        self.run = wandb.init(
            project=project_name,
            name=run_name,
            config=config
        )

    def log_metrics(self, metrics):
        self.run.log(metrics)

    def log_images(self, image, prediction, ground_truth):
        wandb_image = wandb.Image(image,
                    masks = {
                        "prediction": {
                            "mask_data": prediction
                        },
                        "ground_truth": {
                            "mask_data": ground_truth
                        }
                    })
        
        self.run.log({
            "segmentation": wandb_image
        })

    def finish(self):
        self.run.finish()

    