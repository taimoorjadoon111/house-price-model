import numpy as np 
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
import matplotlib.pyplot as plt
import zipfile
from xgboost import XGBRegressor


zip_path = r"C:\Users\Laptop\Downloads\archive.zip"
with zipfile.ZipFile(zip_path, 'r') as z:
    with z.open('train (1).csv') as f:
        df = pd.read_csv(f)


     
none_cols = ['PoolQC', 'MiscFeature', 'Alley', 'Fence', 'FireplaceQu',
             'GarageType', 'GarageFinish', 'GarageQual', 'GarageCond',
             'BsmtQual', 'BsmtCond', 'BsmtExposure', 'BsmtFinType1',
             'BsmtFinType2', 'MasVnrType']


df[none_cols] = df[none_cols].fillna('None')


df['MasVnrArea'] = df['MasVnrArea'].fillna(0)


df['GarageYrBlt'] = df['GarageYrBlt'].fillna(0)


df['LotFrontage'] = df['LotFrontage'].fillna(df['LotFrontage'].median())


df['Electrical'] = df['Electrical'].fillna(df['Electrical'].mode()[0])

df = pd.get_dummies(df, drop_first=True)




plt.figure(figsize=(10, 6))
plt.scatter(df['GrLivArea'], df['SalePrice'], alpha=0.5, color='blue')

X = df.drop(['SalePrice', 'Id'], axis=1)  
y = df['SalePrice']  



X_train, X_val, y_train, y_val = train_test_split(
    X, y, 
    test_size=0.2,      
    random_state=42     
)



model = XGBRegressor(
    n_estimators=1000,   #
    learning_rate=0.05,  
    random_state=42      
)

model.fit(X_train, y_train)



predictions = model.predict(X_val)


mae = mean_absolute_error(y_val, predictions)
rmse = np.sqrt(mean_squared_error(y_val, predictions))

print(f"\nMAE  : ${mae:,.0f}")
print(f"RMSE : ${rmse:,.0f}")



with zipfile.ZipFile(zip_path, 'r') as z:
    with z.open('test (1).csv') as f:
        test_df = pd.read_csv(f)


test_df[none_cols] = test_df[none_cols].fillna('None')
test_df['MasVnrArea'] = test_df['MasVnrArea'].fillna(0)
test_df['GarageYrBlt'] = test_df['GarageYrBlt'].fillna(0)
test_df['LotFrontage'] = test_df['LotFrontage'].fillna(test_df['LotFrontage'].median())
test_df['Electrical'] = test_df['Electrical'].fillna(test_df['Electrical'].mode()[0])


test_df = pd.get_dummies(test_df, drop_first=True)


test_df = test_df.reindex(columns=X_train.columns, fill_value=0)


test_predictions = model.predict(test_df)


submission = pd.DataFrame({
    'Id': pd.read_csv(zipfile.ZipFile(zip_path).open('test (1).csv'))['Id'],
    'SalePrice': test_predictions
})
submission.to_csv('submission.csv', index=False)
print("submission.csv saved! ")
print(submission.head())









 


