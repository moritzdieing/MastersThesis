import torch
import pytorch_lightning as pl


class DeepHillLightningModule(pl.LightningModule):
    """
    LightningModule wrapping SameBranchScaleSpeciesRichnessPredictor
    (or benchmark variants).
    """

    def __init__(
        self,
        model: torch.nn.Module,
        lr: float = 1e-4,
        weight_decay: float = 1e-4,
        patience: int = 2,
    ):
        super().__init__()
        self.model = model
        self.criterion = torch.nn.MSELoss()

        self.lr = lr
        self.weight_decay = weight_decay
        self.scheduler_patience = patience

        self.save_hyperparameters(ignore=["model"])

    def forward(self, x, sr, res):
        return self.model(x, sr, res)

    def training_step(self, batch, batch_idx):
        x, sr, res, y = batch

        #print(f"Input - min: {x.min():.4f}, max: {x.max():.4f}, has NaN: {torch.isnan(x).any()}")
        #print(f"Label - min: {y.min():.4f}, max: {y.max():.4f}, has NaN: {torch.isnan(y).any()}")
        preds = self(x, sr, res)
        #print(f"Pred - min: {preds.min():.4f}, max: {preds.max():.4f}, has NaN: {torch.isnan(preds).any()}")
        loss = self.criterion(preds, y)

        self.log(
            "train_loss",
            loss,
            on_epoch=True,
            prog_bar=True,
            sync_dist=False,
        )
        return loss

    def validation_step(self, batch, batch_idx):
        x, sr, res, y = batch
        preds = self(x, sr, res)
        loss = self.criterion(preds, y)

        self.log(
            "val_loss",
            loss,
            on_epoch=True,
            prog_bar=True,
            sync_dist=False,
        )
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(
            self.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=self.scheduler_patience,
            threshold=1e-4,
            min_lr=1e-6,
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val_loss",
            },
        }
