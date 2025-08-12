from sklearn.metrics import r2_score
import pickle

def cpu(sentence):
    sentence = sentence.split(" ")
    sentence = sentence[:3]
    sentence = " ".join(sentence)
    return sentence

def Gpu(sentence):
    sentence = sentence.split(" ")
    sentence = sentence[:1]
    sentence = " ".join(sentence)
    return sentence


def save_model(model):
    with open("models/model.pkl", "wb") as f:
        pickle.dump(model,f)

def model_load(model_path):
    with open(model_path,"rb") as file1:
        return pickle.load(file1) 


def score(x,y):
  score = r2_score(x,y)
  print(score)      