```mermaid
graph TD
    A[输入层: 28×28×1 图像] --> B[卷积层 1:<br/>6个5×5滤波器,<br/>padding=same,<br/>ReLU激活函数]
    B --> C[最大池化层:<br/>2×2池化窗口,<br/>步长为2]
    C --> D[卷积层 2:<br/>16个5×5滤波器,<br/>padding=same,<br/>ReLU激活函数]
    D --> E[最大池化层:<br/>2×2池化窗口,<br/>步长为2]
    E --> F[展平层:<br/>将特征图转为一维向量]
    F --> G[全连接层 1:<br/>120个节点,<br/>ReLU激活函数]
    G --> H[全连接层 2:<br/>84个节点,<br/>ReLU激活函数]
    H --> I[输出层:<br/>10个节点,<br/>Softmax激活函数]
    
    style A fill:#FFE4B5,stroke:#333
    style B fill:#87CEEB,stroke:#333
    style C fill:#87CEEB,stroke:#333
    style D fill:#87CEEB,stroke:#333
    style E fill:#87CEEB,stroke:#333
    style F fill:#98FB98,stroke:#333
    style G fill:#98FB98,stroke:#333
    style H fill:#98FB98,stroke:#333
    style I fill:#FFB6C1,stroke:#333
    
    classDef convLayer fill:#87CEEB,stroke:#333;
    classDef poolingLayer fill:#87CEEB,stroke:#333;
    classDef flattenLayer fill:#98FB98,stroke:#333;
    classDef denseLayer fill:#98FB98,stroke:#333;
    classDef outputLayer fill:#FFB6C1,stroke:#333;
    classDef inputLayer fill:#FFE4B5,stroke:#333;
```