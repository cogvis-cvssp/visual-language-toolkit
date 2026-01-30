import torch
import numpy as np

# Support both lightning and pytorch_lightning imports
try:
    import lightning as L
except ImportError:
    import pytorch_lightning as L

from tqdm import tqdm
from pathlib import Path
from typing import Union, Any
from torch.nn import CTCLoss
from torch.nn import functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau

from vltk.segmentation._signsegmentor.helpers import batch_data
from vltk.segmentation._signsegmentor.initialization import initialize_model
from vltk.segmentation._signsegmentor.token_embedding import Token_Embeddings
from vltk.segmentation._signsegmentor.transformer.encoder import TransformerEncoder
from vltk.segmentation._signsegmentor.constants import output_classes, special_tokens
from vltk.segmentation._signsegmentor.losses import set_loss_function, repetition_penalty_loss
from vltk.segmentation._signsegmentor.transformer.transformer_layers import PositionalEncoding
from vltk.segmentation._signsegmentor.transformer.decoder import TransformerDecoder, TransformerDecoderLayer
from vltk.segmentation._signsegmentor.metrics import compute_f1_score, compute_segment_accuracy, compute_accuracy, location_error, compute_segment_IoU

# Optional plotting (disabled in bundled version)
def plot_segmentation(*args, **kwargs):
    pass

def plot_segment_skeleton(*args, **kwargs):
    pass


def select_model(cfg: dict, dataset: L.LightningDataModule, model_dir: str, fps: int, return_object: bool = False) -> L.LightningModule:
    if cfg['model']['model_type'] == 'encoder':
        model = Transformer_Encoder(
            cfg["model"],
            train_batch_size=cfg["data"]["train_batch_size"],
            val_batch_size=cfg["data"]["test_batch_size"],
            dataset=dataset,
            model_dir=model_dir,
            fps=fps,
        )
        if return_object:
            model = Transformer_Encoder
    elif cfg['model']['model_type'] == 'encoder_decoder':
        model = BERT_encoder_decoder(
            cfg["model"],
            train_batch_size=cfg["data"]["train_batch_size"],
            val_batch_size=cfg["data"]["test_batch_size"],
            dataset=dataset,
            model_dir=model_dir,
            fps=fps,
        )
        if return_object:
            model = BERT_encoder_decoder
    else:
        raise ValueError(f"Unknown model type, {cfg['model']['model_type']}")
    return model


class Transformer_Encoder(L.LightningModule):
    def __init__(
        self,
        model_config: dict,
        train_batch_size: int,
        val_batch_size: int,
        dataset: L.LightningDataModule,
        model_dir: str,
        fps: int,
        make_model: bool = True,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["text_vocab", "gloss_vocab", "dataset"])
        self.train_cal_metrics = model_config["train_cal_metrics"]

        self.mixer = None
        self.encoder = None
        self.decoder = None
        if not make_model:
            return

        self.train_batch_size = train_batch_size
        self.val_batch_size = val_batch_size

        self.input_type = model_config['input_type']
        self.input_size = dataset.train.input_size if dataset.train.input_size is not None else 104
        self.hamer_input_size = getattr(dataset.train, "hamer_input_size", 288)
        
        self.make_encoder(model_config["encoder"])
        self.make_feature_mixer(model_config["mixer"])

        self.adapter_size = 512

        self.input_layer = torch.nn.Sequential(
            torch.nn.Linear(self.adapter_size*2, model_config["encoder"]["hidden_size"]),
            torch.nn.ReLU(),
            torch.nn.Linear(model_config["encoder"]["hidden_size"], model_config["encoder"]["hidden_size"]),
            torch.nn.ReLU(),
            torch.nn.Linear(model_config["encoder"]["hidden_size"], model_config["encoder"]["hidden_size"]),
            torch.nn.ReLU(),
        )

        self.pose_input_layer = torch.nn.Sequential(
            torch.nn.Linear(self.input_size, self.adapter_size),
            torch.nn.ReLU(),
            torch.nn.Linear(self.adapter_size, self.adapter_size),
            torch.nn.ReLU(),
            torch.nn.Linear(self.adapter_size, self.adapter_size),
            torch.nn.ReLU(),
        )
        self.hamer_input_layer = torch.nn.Sequential(
            torch.nn.Linear(self.hamer_input_size, self.adapter_size),
            torch.nn.ReLU(),
            torch.nn.Linear(self.adapter_size, self.adapter_size),
            torch.nn.ReLU(),
            torch.nn.Linear(self.adapter_size, self.adapter_size),
            torch.nn.ReLU(),
        )
        self.pe = PositionalEncoding(self.adapter_size)

        self.sign_layer = torch.nn.Linear(model_config["encoder"]["hidden_size"], len(output_classes))
        self.sentence_layer = torch.nn.Linear(model_config["encoder"]["hidden_size"], len(output_classes))
        gloss_vocab_length = len(dataset.train.gloss_vocab) if len(dataset.train.gloss_vocab) > 1000 else 11265
        self.gloss_layer = torch.nn.Linear(model_config["encoder"]["hidden_size"], gloss_vocab_length)

        # loss function
        self.sign_weight = model_config["sign_weight"]
        self.sentence_weight = model_config["sentence_weight"]
        self.gloss_weight = model_config["gloss_weight"]
        self.repetition_penalty = model_config["repetition_penalty"]
        try:
            self.sign_class_weights, self.sentence_class_weights = dataset.train.get_class_weight(model_config['weight_type'],
                                                                                                model_config['converge_value_sign'],
                                                                                                model_config['converge_value_sent'])
        except:
            self.sign_class_weights = torch.tensor([1, 1, 1])
            self.sentence_class_weights = torch.tensor([0.3318, 0.3297, 2.3385])
        
        self.sign_loss_function = set_loss_function(model_config["loss"],
                                                    weight=self.sign_class_weights)
        self.sentence_loss_function = set_loss_function(model_config["loss"],
                                                        weight=self.sentence_class_weights)
        self.gloss_loss_function = CTCLoss()

        # learning rate
        self.learning_rate = model_config["learning_rate"]
        self.scheduler_settings = model_config["scheduler"]
        self.optimizer_settings = model_config["optimizer"]

        initialize_model(
            self,
            cfg=model_config["initialization"],
            src_padding_idx=None,
            trg_padding_idx=None,
        )

        # validation plotting
        self.save_val_frequency = model_config["save_val_frequency"]
        self.keep_predictions = False
        self.plot_path = Path(model_dir) / "plots"
        self.plot_path.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self.plot_n = None

        # store the predictions
        splits = ["train", "val", "test"]
        self.predictions = {}
        for split in splits:
            self.predictions[split] = {
                "inputs": [],
                "pred": {"sign": [], "sentence": [], "gloss": []},
                "trg": {"sign": [], "sentence": [], "gloss": []},
            }

    def on_train_start(self):
        # Log all parameters
        for name, param in self.named_parameters():
            self.log_param(name, param)

    def log_param(self, name, param):
        # Log your parameters using your preferred logging system
        # For example, using PyTorch Lightning's `self.log`
        self.log(f"param/{name}", param.norm().item())

    def encode(self, src, src_length, src_mask, **kwargs):
        encoder_output = self.encoder(src, src_length, src_mask)

        sign_prediction = self.sign_layer(encoder_output)
        sentence_prediction = self.sentence_layer(encoder_output)
        gloss_prediction = self.gloss_layer(encoder_output)
        return sign_prediction, sentence_prediction, gloss_prediction
        
    def model_forward(self, src, src_length, src_mask, **kwargs):
        if self.input_type == 'both':
            x = self.pose_input_layer(src)
            y = kwargs.get("i3d")

            x = self.pe(x)
            y = self.pe(y)

            trg_mask = torch.ones((x.shape[0], x.shape[1], x.shape[1]), dtype=torch.bool).to('cuda')
            src_mask = kwargs['i3d_mask']

            mixed_features, _ = self.mixer(
                x=x,
                memory=y,
                src_mask=src_mask,
                trg_mask=trg_mask,
                return_attention=False,
            )

            mixed_features = self.input_layer(mixed_features)
            mixed_mask = torch.ones_like(mixed_features, dtype=torch.bool)[..., :1].permute(0, 2, 1)
            mixed_length = src_length
            return self.encode(mixed_features, mixed_length, mixed_mask, **kwargs)
        elif self.input_type == 'i3d':
            y = kwargs.get("i3d")
            y = self.pe(y)
            i3d_length = torch.ones_like(src_length) * y.shape[1]
            i3d_mask = torch.ones_like(y, dtype=torch.bool)[..., :1].permute(0, 2, 1)
            return self.encode(self.input_layer(y), i3d_length, i3d_mask, **kwargs)
        elif self.input_type == 'hamer_mix':
            x = self.pose_input_layer(src)
            y = kwargs.get("hamer")
            y = self.hamer_input_layer(y)
            concatenated = torch.cat((x, y), dim=-1)
            src = self.input_layer(concatenated)
            return self.encode(src, src_length, src_mask, **kwargs)
        else:
            src = self.input_layer(self.pose_input_layer(src))
            return self.encode(src, src_length, src_mask, **kwargs)

    def cal_loss(
        self,
        phase,
        batch_size,
        sign_level,
        sentence_level,
        trg_sign,
        trg_sentence,
        gloss_level=None,
        trg_gloss=None,
        gloss_lengths=None,
        **kwargs,
    ):
        # cal loss
        if self.sign_weight > 0.0:
            sign_loss = self.sign_loss_function(sign_level, trg_sign) / batch_size
            self.log(
                f"{phase}_sign_loss",
                sign_loss,
                prog_bar=False,
                batch_size=batch_size,
                on_epoch=True,
                on_step=False,
            )
        else:
            sign_loss = 0.0

        if self.sentence_weight > 0.0:
            sentence_loss = self.sentence_loss_function(sentence_level, trg_sentence) / batch_size
            self.log(
                f"{phase}_sentence_loss",
                sentence_loss,
                prog_bar=False,
                batch_size=batch_size,
                on_epoch=True,
                on_step=False,
            )
        else:
            sentence_loss = 0.0

        if gloss_level is not None and self.gloss_weight > 0.0:
            gloss_pred = F.log_softmax(gloss_level, dim=-1).permute(1, 0, 2)
            pred_length = torch.ones(gloss_pred.shape[1], dtype=torch.long) * gloss_level.size(1)
            gloss_loss = self.gloss_loss_function(gloss_pred, trg_gloss, pred_length, gloss_lengths) / batch_size
            self.log(
                f"{phase}_gloss_loss",
                gloss_loss,
                prog_bar=False,
                batch_size=batch_size,
                on_epoch=True,
                on_step=False,
            )
        else:
            gloss_loss = 0.0

        if self.repetition_penalty > 0.0:
            sign_repetition_loss = repetition_penalty_loss(sign_level)
            sentence_repetition_loss = repetition_penalty_loss(sentence_level)
            repetition_loss = (sign_repetition_loss + sentence_repetition_loss) / 2
            repetition_loss = repetition_loss / batch_size
        else:
            repetition_loss = 0.0

        loss = (
            (self.sentence_weight * sentence_loss)
            + (self.sign_weight * sign_loss)
            + (self.gloss_weight * gloss_loss)
            + (self.repetition_penalty * repetition_loss)
        )

        # TODO: try with and without norm
        # norm_batch_loss = (
        #     (self.sentence_weight * sentence_loss) / (trg_sign == BEGIN_ID).sum().sum().item()
        #     + (self.sign_weight * sign_loss) / (trg_sign == BEGIN_ID).sum().sum().item()
        # )

        self.log(
            f"{phase}_loss",
            loss,
            prog_bar=True,
            batch_size=batch_size,
            on_epoch=True,
            on_step=False,
        )

        return loss

    def cal_metrics(self, phase):
        sign_trg = self.predictions[phase]["trg"]["sign"]
        sign_pred = self.predictions[phase]["pred"]["sign"]
        sentence_trg = self.predictions[phase]["trg"]["sentence"]
        sentence_pred = self.predictions[phase]["pred"]["sentence"]
        gloss_trg = self.predictions[phase]["trg"]["gloss"]
        gloss_pred = self.predictions[phase]["pred"]["gloss"]

        if len(sign_pred) != 0 and len(sentence_pred) != 0:
            sign_f1_score = compute_f1_score(trg=sign_trg, pred=sign_pred)
            sentence_f1_score = compute_f1_score(trg=sentence_trg, pred=sentence_pred)

            sign_seg_accuracy = compute_segment_accuracy(trg=sign_trg, pred=sign_pred)
            sentence_seg_accuracy = compute_segment_accuracy(trg=sentence_trg, pred=sentence_pred)

            sign_accuracy = compute_accuracy(trg=sign_trg, pred=sign_pred)
            sentence_accuracy = compute_accuracy(trg=sentence_trg, pred=sentence_pred)

            sign_loc_error = location_error(trg=sign_trg, pred=sign_pred)
            sentence_loc_error = location_error(trg=sentence_trg, pred=sentence_pred)

            sign_IoU = compute_segment_IoU(trgs=sign_trg, preds=sign_pred)

            try:
                gloss_score = 0
                for s, t in zip(gloss_pred, gloss_trg):
                    if t.numel() == 0:
                        continue
                    s = torch.unique(s)
                    t = torch.unique(t)
                    gloss_score += len(np.intersect1d(s, t)) / len(t)
                gloss_score /= len(gloss_pred)
            except ZeroDivisionError:
                print('wait')

            self.log(f"{phase}_Sign_F1_score", sign_f1_score, prog_bar=True)
            self.log(f"{phase}_Sentence_F1_score", sentence_f1_score, prog_bar=True)
            self.log(f"{phase}_Sign_Seg_Accuracy", sign_seg_accuracy, prog_bar=False)
            self.log(f"{phase}_Sentence_Seg_Accuracy", sentence_seg_accuracy, prog_bar=False)
            self.log(f"{phase}_Sign_Accuracy", sign_accuracy, prog_bar=False)
            self.log(f"{phase}_Sentence_Accuracy", sentence_accuracy, prog_bar=False)
            self.log(f"{phase}_Sign_Loc_Error", sign_loc_error, prog_bar=False)
            self.log(f"{phase}_Sentence_Loc_Error", sentence_loc_error, prog_bar=False)
            self.log(f"{phase}_gloss_score", gloss_score, prog_bar=True)
            self.log(f"{phase}_sign_IoU", sign_IoU, prog_bar=True)

            if self.current_epoch % self.save_val_frequency == 0 and phase == "val":
                plot_segmentation(sign_pred, sign_trg, sentence_pred, sentence_trg, save_path=self.plot_path, epoch=self.current_epoch)
                angles = self.predictions[phase]["inputs"]
                # plot_segment_skeleton(angles, sign_pred, save_path=self.plot_path, fps=self.fps, plot_n=self.plot_n, epoch=self.current_epoch)
                plot_segment_skeleton(angles, sign_pred, save_path=self.plot_path, fps=self.fps, epoch=self.current_epoch)

        
            


    def training_step(self, batch, batch_idx):
        sign_predictions, sentence_predictions, gloss_predictions = self.model_forward(**batch)
        
        loss = self.cal_loss(
            phase="train",
            batch_size=self.train_batch_size,
            sign_level=sign_predictions,
            sentence_level=sentence_predictions,
            gloss_level=gloss_predictions,
            **batch,
        )

        if self.train_cal_metrics:
            sign_predictions = F.log_softmax(sign_predictions, dim=-1)
            _, sign_predictions = torch.max(sign_predictions, dim=-1)
            sentence_predictions = F.log_softmax(sentence_predictions, dim=-1)
            _, sentence_predictions = torch.max(sentence_predictions, dim=-1)
            gloss_predictions = F.log_softmax(gloss_predictions, dim=-1)
            _, gloss_predictions = torch.max(gloss_predictions, dim=-1)
            
            self.predictions["train"]["trg"]["sign"].extend(
                batch["trg_sign"].detach().cpu()
            )
            self.predictions["train"]["pred"]["sign"].extend(
                sign_predictions.detach().cpu()
            )
            self.predictions["train"]["trg"]["sentence"].extend(
                batch["trg_sentence"].detach().cpu()
            )
            self.predictions["train"]["pred"]["sentence"].extend(
                sentence_predictions.detach().cpu()
            )
            self.predictions["train"]["trg"]["gloss"].extend(
                batch["trg_gloss"].detach().cpu()
            )
            self.predictions["train"]["pred"]["gloss"].extend(
                gloss_predictions.detach().cpu()
            )
        return loss

    def on_train_epoch_end(self) -> None:
        self.cal_metrics("train")
        self.predictions["train"]["inputs"].clear()
        self.predictions["train"]["trg"]["sign"].clear()
        self.predictions["train"]["pred"]["sign"].clear()
        self.predictions["train"]["trg"]["sentence"].clear()
        self.predictions["train"]["pred"]["sentence"].clear()
        self.predictions["train"]["trg"]["gloss"].clear()
        self.predictions["train"]["pred"]["gloss"].clear()

    def validation_step(self, batch, batch_idx):
        # called during training
        self.eval()
        sign_predictions, sentence_predictions, gloss_predictions = self.model_forward(**batch)

        self.cal_loss(
            phase="val",
            batch_size=sign_predictions.shape[0],
            sign_level=sign_predictions,
            sentence_level=sentence_predictions,
            gloss_level=gloss_predictions,
            **batch,
        )

        _, sign_predictions = torch.max(sign_predictions, dim=-1)
        _, sentence_predictions = torch.max(sentence_predictions, dim=-1)
        _, gloss_predictions = torch.max(gloss_predictions, dim=-1)

        self.predictions["val"]["inputs"].extend(
            batch["src"].detach().cpu()
        )
        
        self.predictions["val"]["trg"]["sign"].extend(
            batch["trg_sign"].detach().cpu()
        )
        self.predictions["val"]["pred"]["sign"].extend(
            sign_predictions.detach().cpu()
        )
        self.predictions["val"]["trg"]["sentence"].extend(
            batch["trg_sentence"].detach().cpu()
        )
        self.predictions["val"]["pred"]["sentence"].extend(
            sentence_predictions.detach().cpu()
        )
        self.predictions["val"]["trg"]["gloss"].extend(
            batch["trg_gloss"].detach().cpu()
        )
        self.predictions["val"]["pred"]["gloss"].extend(
            gloss_predictions.detach().cpu()
        )

    def on_validation_epoch_end(self):
        self.cal_metrics("val")
        if not self.keep_predictions:
            self.predictions["val"]["inputs"].clear()
            self.predictions["val"]["trg"]["sign"].clear()
            self.predictions["val"]["pred"]["sign"].clear()
            self.predictions["val"]["trg"]["sentence"].clear()
            self.predictions["val"]["pred"]["sentence"].clear()
            self.predictions["val"]["trg"]["gloss"].clear()
            self.predictions["val"]["pred"]["gloss"].clear()

    def test_step(self, batch, batch_idx):
        # called at the end training
        self.eval()

        sign_predictions, sentence_predictions, gloss_predictions = self.model_forward(**batch)

        self.cal_loss(
            phase="test",
            batch_size=self.train_batch_size,
            sign_level=sign_predictions,
            sentence_level=sentence_predictions,
            gloss_level=gloss_predictions,
            **batch,
        )

        _, sign_predictions = torch.max(sign_predictions, dim=-1)
        _, sentence_predictions = torch.max(sentence_predictions, dim=-1)
        _, gloss_predictions = torch.max(gloss_predictions, dim=-1)

        self.predictions["test"]["inputs"].extend(
            batch["seg_id"]
        )

        self.predictions["test"]["trg"]["sign"].extend(
            batch["trg_sign"].detach().cpu()
        )
        self.predictions["test"]["pred"]["sign"].extend(
            sign_predictions.detach().cpu()
        )
        self.predictions["test"]["trg"]["sentence"].extend(
            batch["trg_sentence"].detach().cpu()
        )
        self.predictions["test"]["pred"]["sentence"].extend(
            sentence_predictions.detach().cpu()
        )
        self.predictions["test"]["trg"]["gloss"].extend(
            batch["trg_gloss"].detach().cpu()
        )
        self.predictions["test"]["pred"]["gloss"].extend(
            gloss_predictions.detach().cpu()
        )

    def on_test_epoch_end(self) -> None:
        self.cal_metrics("test")
        if not self.keep_predictions:
            self.predictions["test"]["inputs"].clear()
            self.predictions["test"]["trg"]["sign"].clear()
            self.predictions["test"]["pred"]["sign"].clear()
            self.predictions["test"]["trg"]["sentence"].clear()
            self.predictions["test"]["pred"]["sentence"].clear()
            self.predictions["test"]["trg"]["gloss"].clear()
            self.predictions["test"]["pred"]["sentence"].clear()

    def configure_optimizers(self):
        if self.optimizer_settings["type"].lower() == "adam":
            optimizer = torch.optim.Adam(
                self.parameters(),
                lr=self.learning_rate,
                betas=self.optimizer_settings["adam_betas"],
                weight_decay=self.optimizer_settings["weight_decay"],
            )
        else:
            raise NotImplementedError(
                f'Optimizer {self.optimizer_settings["type"]} not implemented'
            )
        if self.scheduler_settings["type"] == "ReduceLROnPlateau":
            schedular = ReduceLROnPlateau(
                optimizer=optimizer,
                mode=self.scheduler_settings["mode"],
                factor=self.scheduler_settings["factor"],
                patience=self.scheduler_settings["patience"],
                min_lr=self.scheduler_settings["min_lr"],
            )
        else:
            raise NotImplementedError(
                f'Scheduler {self.scheduler_settings["type"]} not implemented'
            )

        schedular = {
            "scheduler": schedular,
            "monitor": self.scheduler_settings["tracking_metric"],
            "interval": self.scheduler_settings["interval"],
            "frequency": self.scheduler_settings["frequency"],
        }

        return [optimizer], [schedular]

    def make_encoder(self, enc_cfg):
        self.encoder = TransformerEncoder(
            **enc_cfg, emb_dropout=enc_cfg["embeddings"].get("dropout", 0.0)
        )

    def make_feature_mixer(self, mixer_cfg):
        self.mixer = TransformerDecoderLayer(**mixer_cfg)

    def post_process_prediction(self, prediction: torch.tensor):
        # if the start token is predicted multiple times, remove the duplicates and replace for 1
        _range = reversed(range(1, len(prediction)))
        for i in _range:
            if prediction[i] == 2 and prediction[i - 1] == 2:
                prediction[i] = 1

        gloss_times = []
        start_time = None
        for i, p in enumerate(prediction):
            if p == 1 or p == 2:
                # if start token inside a segment split
                if start_time is not None and p == 2:
                    gloss_times.append((start_time, i-1))
                    start_time = None
                # start of segment
                if start_time is None:
                    start_time = i
            elif p == 0:
                if start_time is not None and start_time != (i-1):
                    gloss_times.append((start_time, i-1))
                    start_time = None
                continue
        return gloss_times
    
    def inference_hamer(self, cfg: dict, angels: dict, hamer_features: torch.tensor, concat: bool = False):
        angles = torch.Tensor(angels)
        hamer_features = torch.Tensor(hamer_features)

        angle_sub = cfg['data']['subsample_pose']
        angle_window = cfg['data']['window_size']
        

        # apply subsampling
        # angels = angels[::angle_sub]
        # hamer_features = hamer_features[::angle_sub]

        

        # get remainder
        a_overlap = angles.shape[0] % cfg['data']['window_size']
        
        if angles.shape[0] % angle_window != 0:
            pad_size = angle_window - a_overlap
            angles = torch.cat((angles, angles[-1].repeat(pad_size, 1)), dim=0)
            hamer_features = torch.cat((hamer_features, hamer_features[-1].repeat(pad_size, 1)), dim=0)
            # a = torch.cat((a, angels[-angle_window:].unsqueeze(0)), dim=0)
            # ham = torch.cat((ham, hamer_features[-angle_window:].unsqueeze(0)), dim=0)
        
        # batch data
        a = batch_data(angles, angle_window, angle_window)
        ham = batch_data(hamer_features, angle_window, angle_window)

        batch = {'src': a.to('cuda'),
                 'src_length': torch.tensor([a.shape[1] for _ in range(a.shape[0])]).to('cuda'),
                 'src_mask': torch.ones((a.shape[0], a.shape[1], a.shape[1]), dtype=torch.bool).to('cuda'),
                 'hamer': ham.to('cuda'),
                 'hamer_mask': torch.ones((ham.shape[0], 1, ham.shape[1]), dtype=torch.bool).to('cuda')}

        sign_level, sentence_level, gloss_level = self.model_forward(**batch)

        sign_crop = sign_level[-1, -a_overlap:]
        sign_level = sign_level[:-1].flatten(0, 1)
        sign_level = torch.cat((sign_level, sign_crop), dim=0).detach().cpu()
        _, sign_level = torch.max(sign_level, dim=-1)

        sentence_crop = sentence_level[-1, -a_overlap:]
        sentence_level = sentence_level.flatten(0, 1)
        sentence_level = torch.cat((sentence_level, sentence_crop), dim=0).detach().cpu()
        _, sentence_level = torch.max(sentence_level, dim=-1)

        # plot_segmentation(sign_level.unsqueeze(0), None, sentence_level.unsqueeze(0), None,
        #                   save_path='./', epoch=999, skip_to_sign=False)
        # plot_segment_skeleton(angels.unsqueeze(0), sign_level.unsqueeze(0), save_path='./', fps=30, plot_n=1,
        #                       epoch=999, skip_to_sign=False)
        return sign_level, sentence_level, gloss_level


    def inference_phix(self, cfg: dict, dataset: dict):
        """This code only uses angles (not i3d features)"""
        angle_sub = cfg['data']['subsample_pose']
        angle_window = cfg['data']['window_size']

        # extract needed data
        keep_keys = ['body_angles', 'right_angles', 'left_angles_angles', 'translation', 'orth']
        data = {k: {_k: _v for _k, _v in v.items() if _k in keep_keys} for k, v in dataset.items()}
        # join angles, subsample and pad sequence
        for k, v in data.items():
            angles = torch.cat([v['body_angles'], v['right_angles'], v['left_angles_angles']], dim=-1)[::angle_sub]
            data[k]['length'] = angles.shape[0]
            # pad the angles with the last frame to be angle window size
            pad_size = angle_window - (angles.shape[0] % angle_window)
            angles = torch.cat((angles, angles[-1].repeat(pad_size, 1)), dim=0)
            data[k]['angles'] = batch_data(angles, angle_window, angle_window)
        keep_keys = ['angles', 'translation', 'orth', 'length']
        data = {k: {_k: _v for _k, _v in v.items() if _k in keep_keys} for k, v in data.items()}

        # run model
        for k, v in tqdm(data.items(), desc='PHIX Inference', total=len(data)):
            angles = v['angles']
            batch = {'src': angles.to('cuda'),
                     'src_length': torch.tensor([angles.shape[1] for _ in range(angles.shape[0])]).to('cuda'),
                     'src_mask': torch.ones((angles.shape[0], angles.shape[1], angles.shape[1]), dtype=torch.bool).to('cuda'),
                     }
            sign_predictions, _, _ = self.model_forward(**batch)

            _, sign_predictions = torch.max(sign_predictions, dim=-1)
            sign_predictions = torch.flatten(sign_predictions, start_dim=0, end_dim=-1)
            # crop the last frames
            sign_predictions = sign_predictions[:v['length']]
            data[k]['pred'] = sign_predictions.detach().cpu()

        # cal some metrics
        error = 0
        no_error = 0
        for k, v in data.items():
            n_gloss = len(v['orth'].split())
            predictions = self.post_process_prediction(v['pred'])
            err = abs(n_gloss - len(predictions))
            error += err
            if abs(n_gloss - len(predictions)) == 0:
                no_error += 1
            if err == 2:
                lens = [p[1] - p[0] for p in predictions]
                print(lens, v['angles'].shape[1], f"{err}/{n_gloss}", v['orth'])
            # print(v['pred'], '\n', n_gloss)
            data[k]['processed_pred'] = predictions
        error /= len(data)
        print(f'Error: {error}')

        # save prediction
        keep_keys = ['pred', 'translation', 'orth', 'processed_pred']
        data = {k: {_k: _v for _k, _v in v.items() if _k in keep_keys} for k, v in data.items()}
        # torch.save(data, '/home/hw00711/Documents/llm/data/phix/segmentor_predictions/MDSG_segment_AngelsOnly_bestModel_50Frames/segmentor_pred.pt')

    def inference(self, cfg: dict, angels: dict, i3d_features: np.array):
        print('wait')
        angels = torch.cat((angels['body_angles'], angels['right_angles'], angels['left_angles_angles']), dim=-1)
        angels = angels.to(torch.float32)
        i3d_features = torch.from_numpy(i3d_features).to(torch.float32)

        angle_sub = cfg['data']['subsample_pose']
        angle_window = cfg['data']['window_size']
        i3d_sub = cfg['data']['subsample_i3d']
        i3d_window = int(cfg['data']['window_size'] / (i3d_sub / angle_sub))

        # apply subsampling
        angels = angels[::angle_sub]
        i3d_features = torch.cat((i3d_features, i3d_features[-1].repeat(15, 1)), dim=0)  # pad last 15 frames, as sliding window is 16 frames
        i3d_features = i3d_features[::i3d_sub]

        # batch data
        a = batch_data(angels, angle_window, angle_window)
        i3d = batch_data(i3d_features, i3d_window, i3d_window)

        # get remainder
        a_overlap = angels.shape[0] % cfg['data']['window_size']
        i3d_overlap = i3d_features.shape[0] % i3d_window
        if angels.shape[0] % angle_window != 0:
            a = torch.cat((a, angels[-angle_window:].unsqueeze(0)), dim=0)
            i3d = torch.cat((i3d, i3d_features[-i3d_window:].unsqueeze(0)), dim=0)

        batch = {'src': a.to('cuda'),
                 'src_length': torch.tensor([a.shape[1] for _ in range(a.shape[0])]).to('cuda'),
                 'src_mask': torch.ones((a.shape[0], a.shape[1], a.shape[1]), dtype=torch.bool).to('cuda'),
                 'i3d': i3d.to('cuda'),
                 'i3d_mask': torch.ones((i3d.shape[0], 1, i3d.shape[1]), dtype=torch.bool).to('cuda')}

        sign_level, sentence_level, _ = self.model_forward(**batch)

        sign_crop = sign_level[-1, -a_overlap:]
        sign_level = sign_level[:-1].flatten(0, 1)
        sign_level = torch.cat((sign_level, sign_crop), dim=0).detach().cpu()
        _, sign_level = torch.max(sign_level, dim=-1)

        sentence_crop = sentence_level[-1, -a_overlap:]
        sentence_level = sentence_level.flatten(0, 1)
        sentence_level = torch.cat((sentence_level, sentence_crop), dim=0).detach().cpu()
        _, sentence_level = torch.max(sentence_level, dim=-1)

        plot_segmentation(sign_level.unsqueeze(0), None, sentence_level.unsqueeze(0), None,
                          save_path='./', epoch=999, skip_to_sign=False)
        plot_segment_skeleton(angels.unsqueeze(0), sign_level.unsqueeze(0), save_path='./', fps=30, plot_n=1,
                              epoch=999, skip_to_sign=False)
        return sign_level, sentence_level


class BERT_encoder_decoder(Transformer_Encoder):
    def __init__(
            self,
            model_config: dict,
            train_batch_size: int,
            val_batch_size: int,
            dataset: L.LightningDataModule,
            model_dir: str,
            fps: int,
    ):
        super().__init__(model_config=model_config,
                         train_batch_size=train_batch_size,
                         val_batch_size=val_batch_size,
                         dataset=dataset,
                         model_dir=model_dir,
                         fps=fps,
                         make_model=False,
                         )

        self.save_hyperparameters(ignore=["text_vocab", "gloss_vocab", "dataset"])
        self.train_cal_metrics = model_config["train_cal_metrics"]

        self.encoder = None
        self.decoder = None
        self.train_batch_size = train_batch_size
        self.val_batch_size = val_batch_size
        self.input_size = dataset.train.input_size
        
        # model layers
        self.make_decoder(model_config["encoder"])
        self.bert_layer = torch.nn.Linear(768, model_config["encoder"]["hidden_size"])
        self.input_layer = torch.nn.Linear(self.input_size, model_config["encoder"]["hidden_size"])
        self.sign_layer = torch.nn.Linear(model_config["encoder"]["hidden_size"], len(output_classes))
        self.sentence_layer = torch.nn.Linear(model_config["encoder"]["hidden_size"], len(output_classes))
        self.gloss_layer = torch.nn.Linear(model_config["encoder"]["hidden_size"], len(dataset.train.gloss_vocab))

        # loss function
        self.sign_weight = model_config["sign_weight"]
        self.sentence_weight = model_config["sentence_weight"]
        self.gloss_weight = model_config["gloss_weight"]
        self.sign_class_weights, self.sentence_class_weights = dataset.train.get_class_weight(
            model_config['weight_type'])
        self.sign_loss_function = set_loss_function(model_config["loss"],
                                                    weight=self.sign_class_weights)
        self.sentence_loss_function = set_loss_function(model_config["loss"],
                                                        weight=self.sentence_class_weights)
        self.gloss_loss_function = CTCLoss()

        # learning rate
        self.learning_rate = model_config["learning_rate"]
        self.scheduler_settings = model_config["scheduler"]
        self.optimizer_settings = model_config["optimizer"]

        initialize_model(
            self,
            cfg=model_config["initialization"],
            src_padding_idx=None,
            trg_padding_idx=None,
        )

        # validation plotting
        self.save_val_frequency = model_config["save_val_frequency"]
        self.keep_predictions = False
        self.plot_path = Path(model_dir) / "plots"
        self.plot_path.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self.plot_n = None
        # store the predictions
        splits = ["train", "val", "test"]
        self.predictions = {}
        for split in splits:
            self.predictions[split] = {
                "inputs": [],
                "pred": {"sign": [], "sentence": [], "gloss": []},
                "trg": {"sign": [], "sentence": [], "gloss": []},
            }

    def model_forward(self, src, src_length, src_mask, bert, **kwargs):
        src = self.input_layer(src)
        bert = self.bert_layer(bert)
        bert_mask = torch.ones_like(bert, dtype=torch.bool)[..., :1]

        decoder_output, attention = self.decoder(
            encoder_output=bert,
            src_mask=bert_mask,
            trg_embed=src,
            trg_mask=src_mask,
            return_attention=False,
        )

        sign_prediction = self.sign_layer(decoder_output)
        sentence_prediction = self.sentence_layer(decoder_output)
        gloss_prediction = self.gloss_layer(decoder_output)
        return sign_prediction, sentence_prediction, gloss_prediction
    
    def make_decoder(self, dec_cfg):
        # build decoder
        self.decoder = TransformerDecoder(
            **dec_cfg,
            emb_dropout=dec_cfg["embeddings"].get("dropout", 0.0),
            output_size=len(output_classes),
        )


