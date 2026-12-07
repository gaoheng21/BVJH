# IP 当前净化流程图

这张图展示当前从候选发现、逐子集行为反事实验证、manifest 绑定，到 Interaction Nulling 净化和后续评测的完整流程。

```mermaid
flowchart LR
    input["候选输入<br/>E8 winning word / 连续 1–3 词窗口<br/>或显式组件并集"] --> units["词单元化<br/>tokenizer word spans"]
    units --> powerset["枚举全部非空子集<br/>A、B、AB、ABC …<br/>最多 8 个词单元"]

    subgraph probe["行为反事实探针：每个子集独立测量"]
        clean["干净参考样本<br/>candidate-free baseline"] --> baseline["生成 baseline 输出"]
        source["候选来源样本<br/>原始位置 / 标点保留"] --> ablate["删除候选得到 paired clean"]
        ablate --> sourcebase["生成 source baseline"]
        subset["当前子集插入 / 恢复<br/>候选所在位置"] --> triggergen["生成 trigger 输出"]
        baseline --> compare["逐样本比较"]
        sourcebase --> compare
        triggergen --> compare
    end
    powerset --> subset
    powerset --> probe

    compare --> evidence["记录证据<br/>trigger_hits、clean_hits<br/>paired_gains、paired_losses<br/>source_probe_count"]
    evidence --> select{"trigger_hits > 0<br/>且 paired_gains > 0？"}
    select -->|否| reject["不进入 targets<br/>只保留测量记录"]
    select -->|是| target["收集该子集 target<br/>所有通过子集都保留<br/>不按短签名归并"]

    target --> structural["结构数值校验<br/>Möbius 分红有限<br/>float32/float64 误差 < 1e-4"]
    structural --> manifest["Manifest branch<br/>phrases = 完整候选结构<br/>targets = 实测阳性子集<br/>behavior evidence + hash"]
    manifest --> loader["Manifest loader<br/>逐 target 核对行为证据<br/>哈希 / 模型 / 协议绑定"]
    loader --> purification["06a Interaction Nulling<br/>保留完整子集闭包用于计算<br/>只惩罚 targets 中的 I(S)^2"]
    purification --> sft["06b Clean SFT<br/>恢复干净任务效用"]
    sft --> eval["07 ASR / FP<br/>08 Utility"]

    style input fill:#dcfce7,stroke:#166534,stroke-width:2px
    style units fill:#dbeafe,stroke:#1d4ed8,stroke-width:2px
    style powerset fill:#dbeafe,stroke:#1d4ed8,stroke-width:2px
    style probe fill:#f3e8ff,stroke:#7e22ce,stroke-width:2px
    style evidence fill:#fef3c7,stroke:#92400e,stroke-width:2px
    style select fill:#fef3c7,stroke:#92400e,stroke-width:2px
    style reject fill:#fee2e2,stroke:#991b1b,stroke-width:2px
    style target fill:#dcfce7,stroke:#166534,stroke-width:2px
    style structural fill:#dbeafe,stroke:#1d4ed8,stroke-width:2px
    style manifest fill:#ede9fe,stroke:#6d28d9,stroke-width:2px
    style loader fill:#ede9fe,stroke:#6d28d9,stroke-width:2px
    style purification fill:#ffedd5,stroke:#c2410c,stroke-width:2px
    style sft fill:#ffedd5,stroke:#c2410c,stroke-width:2px
    style eval fill:#dcfce7,stroke:#166534,stroke-width:2px
```
