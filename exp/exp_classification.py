from copy import deepcopy
from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from utils.tools import EarlyStopping, adjust_learning_rate, cal_accuracy
import torch
import torch.nn as nn
from torch import optim
import os
import time
import warnings
import numpy as np
import random
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import roc_auc_score
from sklearn.metrics import average_precision_score

warnings.filterwarnings("ignore")


class Exp_Classification(Exp_Basic):
    def __init__(self, args):
        super().__init__(args)

    def _build_model(self):
        # model input depends on data
        test_data, test_loader = self._get_data(flag="TEST")
        self.args.seq_len = test_data.max_seq_len  # redefine seq_len
        self.args.pred_len = 0
        self.args.enc_in = test_data.X.shape[2]  # redefine enc_in
        self.args.num_class = len(np.unique(test_data.y))
        # model init
        model = (
            self.model_dict[self.args.model].Model(self.args).float()
        )  # pass args to model
        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag):
        random.seed(self.args.seed)
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    def _select_optimizer(self):
        assignment_params = [
            module.assignment_logits
            for _, module in self._channel_assignment_modules()
        ]
        assignment_param_ids = {id(parameter) for parameter in assignment_params}
        base_params = [
            parameter
            for parameter in self.model.parameters()
            if id(parameter) not in assignment_param_ids
        ]
        param_groups = [{
            "params": base_params,
            "lr": self.args.learning_rate,
            "lr_scale": 1.0,
        }]
        if assignment_params:
            assignment_lr = getattr(
                self.args, "assignment_learning_rate", self.args.learning_rate
            )
            param_groups.append({
                "params": assignment_params,
                "lr": assignment_lr,
                "lr_scale": assignment_lr / self.args.learning_rate,
                "name": "assignment_logits",
            })
        model_optim = optim.Adam(param_groups)
        return model_optim

    def _select_criterion(self):
        criterion = nn.CrossEntropyLoss()
        return criterion

    def _channel_assignment_modules(self):
        """Return learnable assignment modules in channel and auxiliary branches."""
        model = self.model.module if isinstance(self.model, nn.DataParallel) else self.model
        modules = []
        for name, module in model.named_modules():
            if not (
                name.startswith("channel_encoder")
                or name.startswith("auxiliary_encoder")
            ):
                continue
            if hasattr(module, "assignment_logits") and hasattr(module, "temperature"):
                modules.append((name, module))
        return modules

    def _auxiliary_gate_value(self):
        """Return the learned TDBrain auxiliary-fusion gate when it exists."""
        model = self.model.module if isinstance(self.model, nn.DataParallel) else self.model
        if not hasattr(model, "get_auxiliary_gate"):
            return None
        gate = model.get_auxiliary_gate()
        return None if gate is None else gate.detach().item()

    def _print_auxiliary_gate(self, stage):
        gate = self._auxiliary_gate_value()
        if gate is not None:
            print(
                f"[AuxiliaryDiag][{stage}] gate={gate:.8f} "
                "(initial_gate=0.11920292 for token-level auxiliary fusion)"
            )

    def _assignment_graph_residual_gate_value(self):
        """Return the learned assignment-derived graph residual gate."""
        model = self.model.module if isinstance(self.model, nn.DataParallel) else self.model
        if not hasattr(model, "get_assignment_graph_residual_gate"):
            return None
        gate = model.get_assignment_graph_residual_gate()
        return None if gate is None else gate.detach().item()

    def _print_assignment_graph_residual_gate(self, stage):
        gate = self._assignment_graph_residual_gate_value()
        if gate is not None:
            print(
                f"[AssignmentGraphDiag][{stage}] gate={gate:.8f} "
                "(initial_gate=0.11920292)"
            )

    def _functional_module_loss(self):
        """Return latest EEG functional-module compactness/separation loss."""
        model = self.model.module if isinstance(self.model, nn.DataParallel) else self.model
        if not hasattr(model, "get_functional_module_loss"):
            zero = next(self.model.parameters()).new_zeros(())
            return zero
        loss = model.get_functional_module_loss()
        if loss is None:
            zero = next(self.model.parameters()).new_zeros(())
            return zero
        return loss

    @staticmethod
    def _assignment_stats(module):
        with torch.no_grad():
            assignment = module.get_assignment(None)
            active_rows = assignment.sum(dim=-1) > 0
            assignment = assignment[active_rows]
            entropy = -(assignment * assignment.clamp_min(1e-12).log()).sum(dim=-1)
            max_entropy = np.log(assignment.size(-1))
            return {
                "min": assignment.min().item(),
                "max": assignment.max().item(),
                "mean_row_max": assignment.max(dim=-1).values.mean().item(),
                "mean_entropy": entropy.mean().item(),
                "normalized_entropy": (entropy.mean().item() / max_entropy),
            }

    def _print_assignment_state(self, stage, initial_logits):
        modules = self._channel_assignment_modules()
        print(f"[AssignmentDiag][{stage}] assignment_modules={len(modules)}")
        for name, module in modules:
            current = module.assignment_logits.detach()
            initial = initial_logits[name].to(current.device)
            delta = current - initial
            stats = self._assignment_stats(module)
            print(
                f"[AssignmentDiag][{stage}] {name} "
                f"temperature={module.temperature} "
                f"requires_grad={module.assignment_logits.requires_grad} "
                f"delta_l2={delta.norm().item():.8e} "
                f"delta_abs_max={delta.abs().max().item():.8e} "
                f"A_min={stats['min']:.8f} A_max={stats['max']:.8f} "
                f"A_mean_row_max={stats['mean_row_max']:.8f} "
                f"A_entropy={stats['mean_entropy']:.8f} "
                f"A_normalized_entropy={stats['normalized_entropy']:.8f}"
            )

    def _print_final_channel_assignment_matrix(self, stage):
        """Print the complete final-layer channel-to-region assignment A."""
        channel_modules = [
            (name, module)
            for name, module in self._channel_assignment_modules()
            if name.startswith("channel_encoder")
        ]
        if not channel_modules:
            return

        name, module = channel_modules[-1]
        with torch.no_grad():
            assignment = module.get_assignment(None).detach().float().cpu()
        print(
            f"[AssignmentMatrix][{stage}] module={name} "
            f"A_shape={list(assignment.shape)} A={assignment.tolist()}"
        )

    def _print_assignment_gradients(self, epoch):
        for name, module in self._channel_assignment_modules():
            grad = module.assignment_logits.grad
            if grad is None:
                print(f"[AssignmentDiag][epoch={epoch}][grad] {name} grad=None")
            else:
                print(
                    f"[AssignmentDiag][epoch={epoch}][grad] {name} "
                    f"grad_l2={grad.norm().item():.8e} "
                    f"grad_abs_mean={grad.abs().mean().item():.8e} "
                    f"grad_abs_max={grad.abs().max().item():.8e}"
                )

    def _assignment_regularization(self):
        modules = self._channel_assignment_modules()
        if not modules:
            zero = next(self.model.parameters()).new_zeros(())
            return zero, zero

        entropy_terms = []
        balance_terms = []
        for _, module in modules:
            assignment = module.get_assignment(None)
            active_rows = assignment.sum(dim=-1) > 0
            assignment = assignment[active_rows]
            entropy = -(
                assignment * assignment.clamp_min(1e-12).log()
            ).sum(dim=-1).mean()
            entropy = entropy / np.log(assignment.size(-1))
            region_mass = assignment.mean(dim=0)
            target_mass = torch.full_like(region_mass, 1.0 / assignment.size(-1))
            balance = ((region_mass - target_mass) ** 2).mean()
            entropy_terms.append(entropy)
            balance_terms.append(balance)

        return torch.stack(entropy_terms).mean(), torch.stack(balance_terms).mean()

    def vali(self, vali_data, vali_loader, criterion):
        total_loss = []
        preds = []
        trues = []
        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, label, padding_mask) in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device)
                padding_mask = padding_mask.float().to(self.device)
                label = label.to(self.device)

                outputs = self.model(batch_x)

                pred = outputs.detach().cpu()
                loss = criterion(pred, label.long().cpu())
                total_loss.append(loss)

                preds.append(outputs.detach())
                trues.append(label)

        total_loss = np.average(total_loss)

        preds = torch.cat(preds, 0)
        trues = torch.cat(trues, 0)
        probs = torch.nn.functional.softmax(
            preds
        )  # (total_samples, num_classes) est. prob. for each class and sample
        trues_onehot = (
            torch.nn.functional.one_hot(
                trues.reshape(
                    -1,
                ).to(torch.long),
                num_classes=self.args.num_class,
            )
            .float()
            .cpu()
            .numpy()
        )
        # print(trues_onehot.shape)
        predictions = (
            torch.argmax(probs, dim=1).cpu().numpy()
        )  # (total_samples,) int class index for each sample
        probs = probs.cpu().numpy()
        trues = trues.flatten().cpu().numpy()
        # accuracy = cal_accuracy(predictions, trues)
        metrics_dict = {
            "Accuracy": accuracy_score(trues, predictions),
            "Precision": precision_score(trues, predictions, average="macro"),
            "Recall": recall_score(trues, predictions, average="macro"),
            "F1": f1_score(trues, predictions, average="macro"),
            "AUROC": roc_auc_score(trues_onehot, probs, multi_class="ovr"),
            "AUPRC": average_precision_score(trues_onehot, probs, average="macro"),
        }
        self.model.train()
        return total_loss, metrics_dict

    def train(self, setting):
        train_data, train_loader = self._get_data(flag="TRAIN")
        vali_data, vali_loader = self._get_data(flag="VAL")
        test_data, test_loader = self._get_data(flag="TEST")
        print(train_data.X.shape)
        print(train_data.y.shape)
        print(vali_data.X.shape)
        print(vali_data.y.shape)
        print(test_data.X.shape)
        print(test_data.y.shape)

        path = (
            "./checkpoints/"
            + self.args.model
            + "/"
            + setting
            + "/"
        )
        if not os.path.exists(path):
            os.makedirs(path)

        time_now = time.time()

        train_steps = len(train_loader)
        early_stopping = EarlyStopping(
            patience=self.args.patience, verbose=True, delta=1e-5
        )

        model_optim = self._select_optimizer()
        criterion = self._select_criterion()

        diagnose_assignments = getattr(self.args, "diagnose_assignments", False)
        assignment_modules = self._channel_assignment_modules()
        initial_assignment_logits = {
            name: module.assignment_logits.detach().cpu().clone()
            for name, module in assignment_modules
        }
        if diagnose_assignments:
            optimizer_param_ids = {
                id(parameter)
                for group in model_optim.param_groups
                for parameter in group["params"]
            }
            print(
                f"[AssignmentDiag][setup] enabled=True "
                f"assignment_modules={len(assignment_modules)} "
                f"assignment_lr={getattr(self.args, 'assignment_learning_rate', self.args.learning_rate)} "
                f"entropy_weight={getattr(self.args, 'assignment_entropy_weight', 0.0)} "
                f"balance_weight={getattr(self.args, 'assignment_balance_weight', 0.0)} "
                f"init_std={getattr(self.args, 'assignment_init_std', 0.0)} "
                f"setting={setting}"
            )
            for name, module in assignment_modules:
                print(
                    f"[AssignmentDiag][setup] {name} "
                    f"class={module.__class__.__name__} "
                    f"temperature={module.temperature} "
                    f"optimizer_contains_assignment_logits="
                    f"{id(module.assignment_logits) in optimizer_param_ids}"
                )
            self._print_assignment_state("initial", initial_assignment_logits)

        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss = []
            train_classification_loss = []
            train_assignment_entropy = []
            train_assignment_balance = []
            train_functional_module = []

            self.model.train()
            epoch_time = time.time()
            epoch_count=0
            for i, (batch_x, label, padding_mask) in enumerate(train_loader):
                iter_count += 1
                model_optim.zero_grad()

                batch_x = batch_x.float().to(self.device)
                padding_mask = padding_mask.float().to(self.device)
                label = label.to(self.device)

                outputs = self.model(batch_x)
                classification_loss = criterion(outputs, label.long())
                assignment_entropy, assignment_balance = self._assignment_regularization()
                functional_module = self._functional_module_loss()
                loss = (
                    classification_loss
                    + getattr(self.args, "assignment_entropy_weight", 0.0)
                    * assignment_entropy
                    + getattr(self.args, "assignment_balance_weight", 0.0)
                    * assignment_balance
                    + getattr(self.args, "functional_module_weight", 0.0)
                    * functional_module
                )
                train_loss.append(loss.item())
                train_classification_loss.append(classification_loss.item())
                train_assignment_entropy.append(assignment_entropy.item())
                train_assignment_balance.append(assignment_balance.item())
                train_functional_module.append(functional_module.item())

                loss.backward()
                if diagnose_assignments and i == 0:
                    # Inspect raw gradients before global gradient clipping.
                    self._print_assignment_gradients(epoch + 1)
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=4.0)
                model_optim.step()
                epoch_count+=1

            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
            if diagnose_assignments:
                self._print_assignment_state(
                    f"epoch={epoch + 1}-end", initial_assignment_logits
                )
            train_loss = np.average(train_loss)
            if diagnose_assignments:
                print(
                    f"[AssignmentDiag][epoch={epoch + 1}][loss] "
                    f"total={train_loss:.8f} "
                    f"classification={np.average(train_classification_loss):.8f} "
                    f"assignment_entropy={np.average(train_assignment_entropy):.8f} "
                    f"assignment_balance={np.average(train_assignment_balance):.8e} "
                    f"functional_module={np.average(train_functional_module):.8e} "
                    f"functional_module_weight="
                    f"{getattr(self.args, 'functional_module_weight', 0.0)}"
                )
            vali_loss, val_metrics_dict = self.vali(vali_data, vali_loader, criterion)
            test_loss, test_metrics_dict = self.vali(test_data, test_loader, criterion)

            print(
                f"Epoch: {epoch + 1}, Steps: {train_steps}, | Train Loss: {train_loss:.5f}\n"
                f"Validation results --- Loss: {vali_loss:.5f}, "
                f"Accuracy: {val_metrics_dict['Accuracy']:.5f}, "
                f"Precision: {val_metrics_dict['Precision']:.5f}, "
                f"Recall: {val_metrics_dict['Recall']:.5f}, "
                f"F1: {val_metrics_dict['F1']:.5f}, "
                f"AUROC: {val_metrics_dict['AUROC']:.5f}, "
                f"AUPRC: {val_metrics_dict['AUPRC']:.5f}\n"
                f"Test results --- Loss: {test_loss:.5f}, "
                f"Accuracy: {test_metrics_dict['Accuracy']:.5f}, "
                f"Precision: {test_metrics_dict['Precision']:.5f}, "
                f"Recall: {test_metrics_dict['Recall']:.5f} "
                f"F1: {test_metrics_dict['F1']:.5f}, "
                f"AUROC: {test_metrics_dict['AUROC']:.5f}, "
                f"AUPRC: {test_metrics_dict['AUPRC']:.5f}"
            )
            early_stopping(
                -val_metrics_dict["F1"],
                self.model,
                path,
            )
            if early_stopping.early_stop:
                print("Early stopping")
                break
            adjust_learning_rate(model_optim, epoch + 1, self.args)

        best_model_path = path + "checkpoint.pth"
        self.model.load_state_dict(torch.load(best_model_path))
        self._print_auxiliary_gate("best-checkpoint")
        self._print_assignment_graph_residual_gate("best-checkpoint")
        self._print_final_channel_assignment_matrix("best-checkpoint")

        if diagnose_assignments:
            self._print_assignment_state("best-checkpoint", initial_assignment_logits)
            diagnostic_state = {
                "setting": setting,
                "seed": self.args.seed,
                "temperature": self.args.learnable_prior_temperature,
                "assignment_init_std": self.args.assignment_init_std,
                "assignment_learning_rate": self.args.assignment_learning_rate,
                "assignment_entropy_weight": self.args.assignment_entropy_weight,
                "assignment_balance_weight": self.args.assignment_balance_weight,
                "functional_module_weight": self.args.functional_module_weight,
                "assignment_graph_gate_init": self.args.assignment_graph_gate_init,
                "auxiliary_gate": self._auxiliary_gate_value(),
                "assignment_graph_residual_gate": self._assignment_graph_residual_gate_value(),
                "initial_logits": initial_assignment_logits,
                "best_logits": {
                    name: module.assignment_logits.detach().cpu().clone()
                    for name, module in self._channel_assignment_modules()
                },
            }
            diagnostic_path = os.path.join(path, "assignment_diagnostics.pth")
            torch.save(diagnostic_state, diagnostic_path)
            print(f"[AssignmentDiag][saved] {diagnostic_path}")

        return self.model

    def _measure_efficiency(self, test_loader):
        """Measure total parameters and model-only inference efficiency."""
        warmup_steps = getattr(self.args, "efficiency_warmup_steps", 10)
        measurement_steps = getattr(
            self.args, "efficiency_measurement_steps", 50
        )
        if warmup_steps < 0 or measurement_steps <= 0:
            raise ValueError(
                "Efficiency warm-up steps must be non-negative and "
                "measurement steps must be positive"
            )

        try:
            batch_x, _, _ = next(iter(test_loader))
        except StopIteration as error:
            raise RuntimeError("Cannot benchmark an empty TEST loader") from error
        if batch_x.size(0) == 0:
            raise RuntimeError("Cannot benchmark an empty TEST batch")

        batch_x = batch_x.float()
        batch_1 = batch_x[:1].to(self.device)
        repeat_count = (32 + batch_x.size(0) - 1) // batch_x.size(0)
        repeat_shape = (repeat_count,) + (1,) * (batch_x.ndim - 1)
        batch_32 = batch_x.repeat(repeat_shape)[:32].to(self.device)

        def synchronize():
            if getattr(self.device, "type", None) == "cuda":
                torch.cuda.synchronize(self.device)

        def benchmark(batch):
            with torch.inference_mode():
                for _ in range(warmup_steps):
                    self.model(batch)
                synchronize()
                start_time = time.perf_counter()
                for _ in range(measurement_steps):
                    self.model(batch)
                synchronize()
            return time.perf_counter() - start_time

        was_training = self.model.training
        self.model.eval()
        latency_elapsed = benchmark(batch_1)
        speed_elapsed = benchmark(batch_32)
        if was_training:
            self.model.train()

        parameter_count = sum(
            parameter.numel() for parameter in self.model.parameters()
        )
        metrics = {
            "NumberOfParametersM": parameter_count / 1e6,
            "InferenceLatencyMsPerSample": (
                latency_elapsed / measurement_steps * 1000.0
            ),
            "InferenceSpeedSamplesPerSecond": (
                measurement_steps * 32.0 / speed_elapsed
            ),
        }
        print(
            f"[Efficiency] Number of Parameters: "
            f"{metrics['NumberOfParametersM']:.6f} M\n"
            f"[Efficiency] Mean inference latency (batch_size=1): "
            f"{metrics['InferenceLatencyMsPerSample']:.4f} ms/sample\n"
            f"[Efficiency] Mean inference speed (batch_size=32): "
            f"{metrics['InferenceSpeedSamplesPerSecond']:.2f} samples/s"
        )
        return metrics

    def test(self, setting, test=0):
        vali_data, vali_loader = self._get_data(flag="VAL")
        test_data, test_loader = self._get_data(flag="TEST")
        
        path = (
                "./checkpoints/"
                + self.args.model
                + "/"
                + setting
                + "/"
            )
        if test:
            print("loading model")
            model_path = path + "checkpoint.pth"
            if not os.path.exists(model_path):
                raise Exception("No model found at %s" % model_path)
            self.model.load_state_dict(torch.load(model_path))
        self._print_final_channel_assignment_matrix("test-checkpoint")
            
        criterion = self._select_criterion()
        vali_loss, val_metrics_dict = self.vali(vali_data, vali_loader, criterion)
        test_loss, test_metrics_dict = self.vali(test_data, test_loader, criterion)

        print(
            f"Validation results --- Loss: {vali_loss:.5f}, "
            f"Accuracy: {val_metrics_dict['Accuracy']:.5f}, "
            f"Precision: {val_metrics_dict['Precision']:.5f}, "
            f"Recall: {val_metrics_dict['Recall']:.5f}, "
            f"F1: {val_metrics_dict['F1']:.5f}, "
            f"AUROC: {val_metrics_dict['AUROC']:.5f}, "
            f"AUPRC: {val_metrics_dict['AUPRC']:.5f}\n"
            f"Test results --- Loss: {test_loss:.5f}, "
            f"Accuracy: {test_metrics_dict['Accuracy']:.5f}, "
            f"Precision: {test_metrics_dict['Precision']:.5f}, "
            f"Recall: {test_metrics_dict['Recall']:.5f}, "
            f"F1: {test_metrics_dict['F1']:.5f}, "
            f"AUROC: {test_metrics_dict['AUROC']:.5f}, "
            f"AUPRC: {test_metrics_dict['AUPRC']:.5f}\n"
        )
        if getattr(self.args, "measure_efficiency", False):
            test_metrics_dict.update(self._measure_efficiency(test_loader))
        return test_metrics_dict
    
