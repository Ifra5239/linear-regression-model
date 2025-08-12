from sklearn.linear_model import LinearRegression

def training(x,y):
  model = LinearRegression()
  return model.fit(x,y)

