
import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint

from DeepHill.training.lightning_module import DeepHillLightningModule
from DeepHill.data.lightning_datamodule import CrossValDataModule

    
def run_training(model, device, train_loaders, val_loaders, test_loaders, train_config, data_config, model_folder, filename, fold):
    
    pl.seed_everything(train_config.seed, workers=True)
    lit_model = DeepHillLightningModule(model=model, lr=train_config.lr, weight_decay=train_config.weight_decay)
    model_checkpoint, early_stopping = define_callbacks(train_config, data_config, model_folder, filename, fold)
    datamodule = CrossValDataModule(
        train_dataset=train_loaders[fold].dataset,
        val_dataset=val_loaders[fold].dataset,
        test_dataset=test_loaders[fold].dataset,
        batch_size=128,
    )
    trainer = pl.Trainer(
        max_epochs=train_config.epochs,
        accelerator=device,
        devices=1,
        callbacks=[model_checkpoint, early_stopping],
        enable_progress_bar=False,
        log_every_n_steps=196 # currently for one epoch
    )

    trainer.fit(lit_model, datamodule=datamodule)    
    best_ckpt = trainer.checkpoint_callback.best_model_path
    return best_ckpt
    
def define_callbacks(train_confing, data_config, model_folder, filename, fold):
    model_checkpoint = ModelCheckpoint(
        monitor='val_loss',
        mode='min',
        save_top_k=1,
        dirpath=f'results/{model_folder}/fold_{fold}',
        filename=filename
    )
    
    early_stopping = EarlyStopping(monitor='val_loss', patience=train_confing.patience, mode='min')
    return model_checkpoint, early_stopping