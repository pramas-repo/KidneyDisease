import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import data
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.ensemble import GradientBoostingClassifier

from sklearn.preprocessing import LabelEncoder

from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

import joblib

import warnings
warnings.filterwarnings('ignore')

plt.style.use('fivethirtyeight')
pd.set_option('display.max_columns', 26)
columns = data.columns
dataset = './kidney.csv'

class Ckd:
    def readDataset(self):
        print('--- Reading Dataset ---') 
        self.df= pd.read_csv(dataset)
        self.df.drop('id', axis = 1, inplace = True)
        self.df.columns = data.columns
                
    def datasetInformation(self):
        print('--- Dataset Information ---')
        print(self.df.shape)
        print(self.df.columns)
        print(self.df.dtypes)
        print(self.df.info())  
        print(self.df.head(5)) 
        self.columns = self.df.columns
        print(self.columns)

    def statistics(self):
        print('--- Dataset Statistics ---')
        print(self.df.describe().apply(lambda x: round(x, 2)))    

    def missingValues(self):    
        print('--- Missing Values ---')
        print(self.df.isnull().sum())
        
        print('--- Replacing Missing Values ---')
        for c in self.columns:
            self.df[c].replace(to_replace = '?', value = np.nan, inplace = True)

    def replaceMissingValues(self):
        self.cat_cols = [col for col in self.df.columns if self.df[col].dtype == 'object']
        self.num_cols = [col for col in self.df.columns if self.df[col].dtype != 'object']
        # replacing missing values with mean for numerical columns
        for col in self.num_cols:
            if col != 'class':
                self.df[col].fillna(self.df[col].mean(), inplace = True)
        # replacing missing values with mode for categorical columns
        for col in self.cat_cols:
            if col != 'class':
                self.df[col].fillna(self.df[col].mode()[0], inplace = True)
        
        print('--- After Replacing Missing Values ---')
        print(self.df.isnull().sum())

        # print(self.df['class'].value_counts())
        # print(self.df['class'].value_counts(normalize=True))
        # print(self.df['class'].value_counts(normalize=True).plot(kind='bar'))
        # plt.show()   
    
    def distributionAnalysis(self):
        # pass
        # Extracting categorical and numerical columns
        plt.rcParams.update({'font.size': 8})
        
        plt.figure(figsize = (10, 5))
        plotnumber = 1

        for column in self.num_cols:
            if plotnumber <= 14:
                ax = plt.subplot(3, 5, plotnumber)
                sns.distplot(self.df[column])
                plt.xlabel(column)
                
            plotnumber += 1

        plt.tight_layout()
        plt.show()

        # looking at categorical columns

        plt.figure(figsize = (10, 5))
        plotnumber = 1

        for column in self.cat_cols:
            if plotnumber <= 11:
                ax = plt.subplot(3, 4, plotnumber)
                sns.countplot(self.df[column], palette = 'rocket')
                plt.xlabel(column)
                
            plotnumber += 1

        plt.tight_layout()
        plt.show()
        # plt.figure(figsize = (15, 8))

        # sns.heatmap(self.df.corr(), annot = True, linewidths = 2, linecolor = 'lightgrey')
        # plt.show()

    def dataConversion(self):
        self.df['packed_cell_volume'] = pd.to_numeric(self.df['packed_cell_volume'], errors='coerce')
        self.df['white_blood_cell_count'] = pd.to_numeric(self.df['white_blood_cell_count'], errors='coerce')
        self.df['red_blood_cell_count'] = pd.to_numeric(self.df['red_blood_cell_count'], errors='coerce')    
        print(self.df.head(5))
       
        self.df['diabetes_mellitus'].replace(to_replace = {'\tno':'no','\tyes':'yes',' yes':'yes'},inplace=True)
        self.df['coronary_artery_disease'] = self.df['coronary_artery_disease'].replace(to_replace = '\tno', value='no')
        self.df['class'] = self.df['class'].replace(to_replace = {'ckd\t': 'ckd', 'notckd': 'not ckd'})

        self.df['class'] = self.df['class'].map({'ckd': 0, 'not ckd': 1})
        self.df['class'] = pd.to_numeric(self.df['class'], errors='coerce')

        # looking at unique values in categorical columns

        for col in self.cat_cols:
            print(f"{col} has {self.df[col].unique()} values\n")
        print(self.df['class'].value_counts())      

    def dataPrerocessing(self):
        le = LabelEncoder()
        self.df['class'] = self.df['class'].astype(str)
        self.df['target'] = self.df['class'].apply(lambda x: 1 if 'ckd' in x.lower() \
                                                   else 0)

        if 'id' in self.df.columns:
            self.df = self.df.drop(columns=['id'])
        self.df = self.df.drop(columns=['class'])

        for col in self.df.select_dtypes(include='object').columns:
            self.df[col] = self.df[col].astype(str)
            self.df[col] = le.fit_transform(self.df[col])

    def checkNan(self):
        for col in self.num_cols:
            if col != 'class':
                self.df[col].fillna(self.df[col].mean(), inplace = True)
        # replacing missing values with mode for categorical columns
        for col in self.cat_cols:
            if col != 'class':
                self.df[col].fillna(self.df[col].mode()[0], inplace = True)
        print(self.df.isnull().sum())

    def splitDataset(self):
        ind_col = [col for col in self.df.columns if col != 'target']
        dep_col = 'target'

        X = self.df[ind_col]
        y = self.df[dep_col]
        # Train-test split
        self.X_train, self.X_test, self.y_train, self.y_test = \
            train_test_split(X, y, test_size = 0.30, random_state = 0)
        
    def modelTraining(self):
        # Train model
        self.model = RandomForestClassifier()
        self.model.fit(self.X_train, self.y_train)
        pred = self.model.predict(self.X_test)
        acc = accuracy_score(self.y_test,pred)
        print('--- Prediction ---')
        print(acc)
        # print('--- Model Training ---')
        # print(self.model.score(self.X_test, self.y_test))
        # print('--- Model Accuracy ---') 
        # print(self.model.score(self.X_train, self.y_train))
        # print('--- Model Prediction ---')
        # print(self.model.predict(self.X_test))
        # print('--- Model Prediction Probability ---')
        # print(self.model.predict_proba(self.X_test))
        # print('--- Model Classification Report ---')
        
        # Save model and columns
        joblib.dump(self.model, "model.pkl")
        joblib.dump(self.X_train.columns.tolist(), "feature_names.pkl")    

    def allModelTraining(self):
        models = [] # create an empty list called models
        models.append(('KNN', KNeighborsClassifier()))
        models.append(('DT', DecisionTreeClassifier()))
        models.append(('RF',RandomForestClassifier()))
        # models.append(('GB',GradientBoostingClassifier()))
 
        # models list would be created with 5 algorithm functions
        accs = []  # create an empty list to store results of the algo.
        names = []    # create an empty list to stores names of the algo.
        for name, model in models:
            model.fit(self.X_train, self.y_train)
            pred = model.predict(self.X_test)
            acc = accuracy_score(self.y_test,pred)
            accs.append(acc)
            names.append(name)
        print(names)
        print(accs)    
            
obj = Ckd()
obj.readDataset()     
obj.datasetInformation()
obj.missingValues()
obj.replaceMissingValues()
# obj.distributionAnalysis()
obj.dataConversion()   
obj.dataPrerocessing()
obj.checkNan()
obj.splitDataset()  
obj.modelTraining()
obj.allModelTraining()
