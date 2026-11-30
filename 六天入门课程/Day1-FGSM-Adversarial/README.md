# Day 1: FGSM 对抗攻击

## 学习目标
- 理解什么是对抗样本
- 掌握FGSM攻击原理和代码实现
- 完成对预训练模型的攻击实验

## 运行代码

```bash
python day1_fgsm_attack.py
```

## 核心代码

```python
def fgsm_attack(image, epsilon, gradient):
    sign_gradient = gradient.sign()
    perturbed_image = image + epsilon * sign_gradient
    perturbed_image = torch.clamp(perturbed_image, 0, 1)
    return perturbed_image
```

## 参考

- [Explaining and Harnessing Adversarial Examples](https://arxiv.org/abs/1412.6572)