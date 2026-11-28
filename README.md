# pairwise-multisample-velocity

## 领域

游戏、图形与多媒体

## 主题

管弦采样器的力度分层与复音轮替

## 说明

力度层加载屏障、复音偷取淡出、统一采样时钟。

初始状态下 `av/sampler.py` 中所有函数抛出 `NotImplementedError`，测试全部失败。
修复实现后运行：

```bash
python -m pytest -q
```

期望全部通过。
