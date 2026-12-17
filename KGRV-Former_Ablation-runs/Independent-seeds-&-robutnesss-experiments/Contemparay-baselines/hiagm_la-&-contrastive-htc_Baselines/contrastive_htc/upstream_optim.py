
import math
import torch


class ScheduledOptim:

    def __init__(self, optimizer, lr, n_warmup_steps=4000, init_lr=0.0):
        self._optimizer = optimizer
        self.init_lr = init_lr
        self.n_warmup_steps = n_warmup_steps
        self.n_steps = 0
        self.lr = lr
        self.lr_step = (lr - init_lr) / n_warmup_steps
        self.decay_factor = lr * n_warmup_steps ** 0.5

    def step(self, scaler=None):
        self._update_learning_rate()
        if scaler is None:
            self._optimizer.step()
        else:
            scaler.step(self._optimizer)
            scaler.update()

    def zero_grad(self):
        self._optimizer.zero_grad()

    def _get_lr_scale(self):
        if self.n_steps < self.n_warmup_steps:
            self.lr = self.init_lr + self.n_steps * self.lr_step
        else:
            self.lr = self.decay_factor * self.n_warmup_steps ** -0.5

    def _update_learning_rate(self):
        self.n_steps += 1
        self._get_lr_scale()
        for param_group in self._optimizer.param_groups:
            param_group["lr"] = self.lr

    def state_dict(self):
        return [
            self._optimizer.state_dict(),
            self.init_lr,
            self.n_warmup_steps,
            self.n_steps,
            self.lr,
            self.lr_step,
            self.decay_factor,
        ]

    def load_state_dict(self, param):
        self._optimizer.load_state_dict(param[0])
        (
            self.init_lr,
            self.n_warmup_steps,
            self.n_steps,
            self.lr,
            self.lr_step,
            self.decay_factor,
        ) = param[1:]


class Adam(torch.optim.Optimizer):

    def __init__(
        self,
        params,
        lr=1e-3,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0,
        amsgrad=False,
    ):
        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            amsgrad=amsgrad,
        )
        super().__init__(params, defaults)

    @property
    def supports_memory_efficient_fp16(self):
        return True

    @property
    def supports_flat_params(self):
        return True

    def step(self, closure=None):
        loss = None
        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.data
                if grad.dtype in {torch.float16, torch.bfloat16}:
                    grad = grad.float()
                if grad.is_sparse:
                    raise RuntimeError(
                    )

                amsgrad = group["amsgrad"]
                p_data_fp32 = p.data
                if p.data.dtype in {torch.float16, torch.bfloat16}:
                    p_data_fp32 = p_data_fp32.float()

                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p_data_fp32)
                    state["exp_avg_sq"] = torch.zeros_like(p_data_fp32)
                    if amsgrad:
                        state["max_exp_avg_sq"] = torch.zeros_like(p_data_fp32)
                else:
                    state["exp_avg"] = state["exp_avg"].to(p_data_fp32)
                    state["exp_avg_sq"] = state["exp_avg_sq"].to(p_data_fp32)
                    if amsgrad:
                        state["max_exp_avg_sq"] = state["max_exp_avg_sq"].to(p_data_fp32)

                exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
                if amsgrad:
                    max_exp_avg_sq = state["max_exp_avg_sq"]
                beta1, beta2 = group["betas"]

                state["step"] += 1
                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                if amsgrad:
                    torch.max(max_exp_avg_sq, exp_avg_sq, out=max_exp_avg_sq)
                    denom = max_exp_avg_sq.sqrt().add_(group["eps"])
                else:
                    denom = exp_avg_sq.sqrt().add_(group["eps"])

                bias_correction1 = 1 - beta1 ** state["step"]
                bias_correction2 = 1 - beta2 ** state["step"]
                step_size = group["lr"] * math.sqrt(bias_correction2) / bias_correction1

                if group["weight_decay"] != 0:
                    p_data_fp32.add_(
                        p_data_fp32,
                        alpha=-group["weight_decay"] * group["lr"],
                    )
                p_data_fp32.addcdiv_(exp_avg, denom, value=-step_size)

                if p.data.dtype in {torch.float16, torch.bfloat16}:
                    p.data.copy_(p_data_fp32)

        return loss
