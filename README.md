# Environment Setup
Python 3.14 is recommended.

## 1. Create and Activate Virtual Environment

### Linux

```bash
python3 -m venv .venv
source ./.venv/bin/activate
```

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

## 2. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```
#### For Nvidia GPUs on Windows use the following command:

```bash
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu132
```

## 3. Run Notebook

Pick the notebook you want to run and execute it in your preferred code editor (e.g., VS Code, PyCharm).

# Paper and Dataset References
1. [HMBD Dataset v1](https://github.com/HossamBalaha/HMBD-v1)
2. [Handwritten Arabic Character Recognition for Children Writing Using Convolutional Neural Network](https://link.springer.com/article/10.1007/s44230-023-00024-4)