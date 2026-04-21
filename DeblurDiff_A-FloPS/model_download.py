import gdown

url = "https://drive.google.com/uc?id=1Qisnsc8zIMKz3wqQu1GAOBl7ulejW79S"
gdown.download(url, "model.pth", quiet=False)