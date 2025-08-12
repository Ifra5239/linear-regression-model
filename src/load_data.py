import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn as sk

def load_data(csv_path):
    data=pd.read_csv(csv_path)
    return data
