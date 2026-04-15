import torch
import pytorch_lightning as pl
import torch.nn.functional as F


class DipsNetLightningModule(pl.LightningModule):

    def __init__(
        self,
        model: torch.nn.Module,
        lr: float = 1e-4,
        weight_decay: float = 3e-4,
        patience: int = 2,
        # loss_weights: list = None,
    ):
        super().__init__()
        self.model = model
        self.lr = lr
        self.weight_decay = weight_decay
        self.scheduler_patience = patience

        num_labels = 3
        loss_weights = None
        if loss_weights is not None:
            assert len(loss_weights) == num_labels, \
                f"loss_weights must have {num_labels} elements, got {len(loss_weights)}"
            weights = torch.tensor(loss_weights, dtype=torch.float32)
        else:
            weights = torch.ones(num_labels, dtype=torch.float32)
        self.register_buffer("loss_weights", weights)

        self.save_hyperparameters(ignore=["model"])

    def forward(self, x, sr, res):
        return self.model(x, sr, res)

    def _weighted_mse(self, preds, y):
        # per_label_mse: (num_labels,)
        per_label_mse = F.mse_loss(preds, y, reduction='none').mean(dim=0)
        return (per_label_mse * self.loss_weights).mean()

    def training_step(self, batch, batch_idx):
        x, sr, res, y = batch
        preds = self(x, sr, res)
        loss = self._weighted_mse(preds, y)

        per_label = F.mse_loss(preds, y, reduction='none').mean(dim=0)
        for i, l in enumerate(per_label):
            self.log(f"train_loss_label{i+1}", l, on_epoch=True, prog_bar=False)
        self.log("train_loss", loss, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, sr, res, y = batch
        preds = self(x, sr, res)
        loss = self._weighted_mse(preds, y)

        per_label = F.mse_loss(preds, y, reduction='none').mean(dim=0)
        for i, l in enumerate(per_label):
            self.log(f"val_loss_label{i+1}", l, on_epoch=True, prog_bar=False)
        self.log("val_loss", loss, on_epoch=True, prog_bar=True)
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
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
            "lr_scheduler": {"scheduler": scheduler, "monitor": "val_loss"},
        }