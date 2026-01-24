
import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint

from .lightning_module import DeepHillLightningModule
from data.lightning_datamodule import CrossValDataModule

    
def run_training(model, train_loaders, val_loaders, test_loaders, train_config, data_config, fold):
    
    pl.seed_everything(train_config.seed, workers=True)
    lit_model = DeepHillLightningModule(model=model, lr=train_config.lr, weight_decay=train_config.weight_decay)
    model_checkpoint, early_stopping = define_callbacks(train_config, data_config, fold)
    datamodule = CrossValDataModule(
        train_dataset=train_loaders[fold].dataset,
        val_dataset=val_loaders[fold].dataset,
        test_dataset=test_loaders[fold].dataset,
        batch_size=128,
    )
    trainer = pl.Trainer(
        max_epochs=train_config.epochs,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        callbacks=[model_checkpoint, early_stopping],
    )

    trainer.fit(lit_model, datamodule=datamodule)
    # trainer.test(model=lit_model, datamodule=datamodule,ckpt_path="best") maybe define test method (would have no transform back)
    
    best_ckpt = trainer.checkpoint_callback.best_model_path
    return best_ckpt
    
def define_callbacks(train_confing, data_config, fold):
    res_str = 'var' if data_config.vary_resolution else 'fix'
    obs_str = 'full' if data_config.full_observations else 'partial'
    
    filename = f'DeepHill_best_state_dict_model_{obs_str}_obs_{res_str}_res'
    model_checkpoint = ModelCheckpoint(
        monitor='val_loss',
        mode='min',
        save_top_k=1,
        dirpath=f'results/model_checkpoints/fold_{fold}',
        filename=filename
    )
    
    early_stopping = EarlyStopping(monitor='val_loss', patience=train_confing.patience, mode='min')
    return model_checkpoint, early_stopping