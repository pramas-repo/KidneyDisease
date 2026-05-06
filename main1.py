import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import roc_curve, auc
from sklearn.metrics import mean_squared_error
import joblib

import warnings
warnings.filterwarnings('ignore')

# General declarations
plt.style.use('fivethirtyeight')
pd.set_option('display.max_columns', 26)

class CkdML:
    def readDataset(self):
        print('--- Load Dataset ---')
        self.df=pd.read_csv('./kidney_disease.csv')
        self.df.drop('id', axis = 1, inplace = True)
        self.df.columns = ['age', 'blood_pressure', 'specific_gravity', 'albumin', 'sugar', 'red_blood_cells', 'pus_cell',
              'pus_cell_clumps', 'bacteria', 'blood_glucose_random', 'blood_urea', 'serum_creatinine', 'sodium',
              'potassium', 'haemoglobin', 'packed_cell_volume', 'white_blood_cell_count', 'red_blood_cell_count',
              'hypertension', 'diabetes_mellitus', 'coronary_artery_disease', 'appetite', 'peda_edema',
              'aanemia', 'class']
        
    def understandingDataset(self):
        print('--- Dataset Information ---')
        print('1. Shape of Dataset')
        print(self.df.shape)
        print('2. Dataset Columns')
        print(self.df.columns)
        print('3. Data Types of Columns')
        print(self.df.dtypes)
        print('4. Missing Values in Columns')
        print(self.df.isnull().sum())

    def statisticalAnalysis(self):
        print('--- Statistical Analysis ---')
        print(self.df.describe())

    def columnConversionNumeric(self):
        print('--- Converting Columns to Numeric ---')
        # converting necessary columns to numerical type
        self.df['packed_cell_volume'] = \
            pd.to_numeric(self.df['packed_cell_volume'], errors='coerce')
        self.df['white_blood_cell_count'] = \
            pd.to_numeric(self.df['white_blood_cell_count'], errors='coerce')
        self.df['red_blood_cell_count'] = \
            pd.to_numeric(self.df['red_blood_cell_count'], errors='coerce')

    def extractCatNumFeatures(self):
        print('--- Extract Categorical & Numeric Features ---')
        # Extracting categorical and numerical columns
        self.cat_cols = [col for col in self.df.columns if self.df[col].dtype == 'object']
        self.num_cols = [col for col in self.df.columns if self.df[col].dtype != 'object']

    def findUniqueValues(self):
        # looking at unique values in categorical columns
        print('--- Find Unique Values From Columns ---')
        for col in self.cat_cols:
            print(f"{col} has {self.df[col].unique()} values\n")

    def replaceMissingValues(self):
        # replace incorrect values
        print('--- Replace Missing Values From Columns ---')
        self.df['diabetes_mellitus'].replace(to_replace = {'\tno':'no','\tyes':'yes',' yes':'yes'},inplace=True)
        self.df['coronary_artery_disease'] = self.df['coronary_artery_disease'].replace(to_replace = '\tno', value='no')
        self.df['class'] = self.df['class'].replace(to_replace = {'ckd\t': 'ckd', 'notckd': 'not ckd'})
        self. df['class'] = self.df['class'].map({'ckd': 0, 'not ckd': 1})
        self.df['class'] = pd.to_numeric(self.df['class'], errors='coerce')
        self.cols = ['diabetes_mellitus', 'coronary_artery_disease', 'class']

        for col in self.cols:
            print(f"{col} has {self.df[col].unique()} values\n")

    def distributionAnalysisNumeric(self):
        # checking numerical features distribution
        print('--- Distribution Analysis ---')
        plt.rcParams.update({'font.size': 8})
        
        plt.figure(figsize = (10, 5))
        sns.set_style('darkgrid')
        plt.suptitle('Distribution Analysis on Numeric Features')
        plotnumber = 1

        for column in self.num_cols:
            if plotnumber <= 14:
                ax = plt.subplot(3, 5, plotnumber)
                sns.distplot(self.df[column])
                plt.xlabel(column)
                
            plotnumber += 1
       
        plt.tight_layout()
        plt.savefig('graphs/dist_ana_num.png')
        plt.show()

    def distributionAnalysisCategorical(self):
        # checking numerical features distribution
        print('--- Distribution Analysis ---')
        plt.rcParams.update({'font.size': 8})
        
        plt.figure(figsize = (10, 5))
        sns.set_style('darkgrid')
        plt.suptitle('Distribution Analysis on Categorical Features')
        plotnumber = 1

        for column in self.cat_cols:
            if plotnumber <= 11:
                ax = plt.subplot(3, 4, plotnumber)
                sns.countplot(self.df[column], palette = 'rocket')
                plt.xlabel(column)
                
            plotnumber += 1
       
        plt.tight_layout()
        plt.savefig('graphs/dist_ana_cat.png')
        plt.show()    

    def checkNullValues(self):
        # checking for null values
        print('--- Check Null Values ---')
        print(self.df.isna().sum().sort_values(ascending = False))

        print(self.df[self.num_cols].isnull().sum())
        print(self.df[self.cat_cols].isnull().sum())

    def random_value_imputation(self,feature):
        random_sample = self.df[feature].dropna().sample(self.df[feature].isna().sum())
        random_sample.index = self.df[self.df[feature].isnull()].index
        self.df.loc[self.df[feature].isnull(), feature] = random_sample
        
    def impute_mode(self,feature):
        mode = self.df[feature].mode()[0]
        self.df[feature] = self.df[feature].fillna(mode)

    def replaceNullValues(self):
        # filling num_cols null values using random sampling method
        print('--- Replace Null Values ---')
        for col in self.num_cols:
            self.random_value_imputation(col)
        print(self.df[self.num_cols].isnull().sum())
        # filling "red_blood_cells" and "pus_cell" using random sampling method and rest of cat_cols using mode imputation
        self.random_value_imputation('red_blood_cells')
        self.random_value_imputation('pus_cell')

        for col in self.cat_cols:
            self.impute_mode(col)
        print(self.df[self.cat_cols].isnull().sum())

        for col in self.cat_cols:
            print(f"{col} has {self.df[col].nunique()} categories\n")

    def splitDataset(self):
        print('--- Create X and y Features ---')
        le = LabelEncoder()
        for col in self.cat_cols:
            self.df[col] = le.fit_transform(self.df[col])
        ind_col = [col for col in self.df.columns if col != 'class']
        dep_col = 'class'
        X = self.df[ind_col]
        y = self.df[dep_col]
        # splitting data intp training and test set
        self.X_train, self.X_test, self.y_train, self.y_test = \
            train_test_split(X, y, test_size = 0.30, random_state = 0)
        print('--- Independant Columns ---')
        print(ind_col)

    def modelTraining(self):
        print('--- Model Training & Predictions ---')
        models = []
        self.accs = []
        self.cms = []
        self.crs = []
        self.names = []
        self.rmses = []
        models.append(('KNN',KNeighborsClassifier()))
        models.append(('DT',DecisionTreeClassifier()))
        models.append(('RF',RandomForestClassifier()))
        models.append(('GB',GradientBoostingClassifier()))
        for name, model in models:
            model.fit(self.X_train, self.y_train)
            # accuracy score, confusion matrix and classification report of knn
            pred = model.predict(self.X_test)
            acc = accuracy_score(self.y_test, pred) * 100
            print(f'Output of {name} ::')
            print(f"Accuracy  is {acc}")
            cm = confusion_matrix(self.y_test,pred)
            print(f"Confusion Matrix :- \n{cm}\n")
            cr = classification_report(self.y_test,pred)
            print(f"Classification Report :- \n {cr}")
            # Calculate MSE
            mse = mean_squared_error(self.y_test, pred)
            # Calculate RMSE
            rmse = np.sqrt(mse).round(3)
            print(f"RMSE :- \n {rmse:f}")
            self.names.append(name)
            self.accs.append(acc.round(3))
            self.cms.append(cm)
            self.crs.append(cr)
            self.rmses.append(rmse)
        # end of model training

    def add_labels(self,x, y):
        for i in range(len(x)):
            plt.text(i, y[i], y[i])  # Placing text slightly above the bar

    def comparativeAnalysis(self):
        colors=['indianred','olivedrab','lightseagreen','darkorchid']
        plt.figure(figsize=(10,5))
        sns.set_style('dark')
        plt.grid(True)
        self.add_labels(self.names, self.accs)
        plt.title("Comaratative Analysis of ML Models")
        plt.bar(self.names,self.accs,color=colors)
        plt.savefig('graphs/all_comp_analysis.png')
        plt.show()    

    def allConfusionMatrixDisplay(self):
        # plt.figure(figsize=(10,5))
        # sns.set_style('darkgrid')
        # plt.grid(True)
        # plt.subplot(2,2,1)
        labels = ['CKD', 'Non-CKD']
        fig = plt.figure(figsize=(10,5))
        for i in range(len(self.names)):
            ax = fig.add_subplot(2,2,i+1)
            cax = ax.matshow(self.cms[i], cmap='Blues')
            plt.title('Confusion matrix of the classifier '+self.names[i],fontsize=8)
            fig.colorbar(cax)
            ax.set_xticklabels([''] + labels)
            ax.set_yticklabels([''] + labels)
            plt.xlabel('Predicted')
            plt.ylabel('True')
            for (i, j), val in np.ndenumerate(self.cms[i]):
                ax.text(j, i, f'{val}', ha='center', va='center', color='black')
        plt.tight_layout()     
        plt.savefig('graphs/all_conf_matrix.png')   
        plt.show()

    def allRocCurves(self):
        models=[]
        models.append(('KNN',KNeighborsClassifier()))
        models.append(('DT',DecisionTreeClassifier()))
        models.append(('RF',RandomForestClassifier()))
        models.append(('GB',GradientBoostingClassifier()))
        i=1
        fig = plt.figure(figsize=(10,5))
        for name, model in models:
            model.fit(self.X_train,self.y_train)
            y_probs = model.predict_proba(self.X_test)[:, 1]  # Probability of positive class
            fpr, tpr, thresholds = roc_curve(self.y_test, y_probs)
            roc_auc = auc(fpr, tpr)    
            fig.add_subplot(2,2,i)
            
            plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f}) of {name}' )
            plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')  # Random guess line
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title('Receiver Operating Characteristic (ROC) of ' + name)
            plt.legend(loc="lower right")
            plt.grid(True)
            i+=1
        plt.tight_layout()    
        plt.savefig('graphs/all_roc_curves.png')
        plt.show()

    def allRootMeanSquaredErrors(self):
        fig = plt.figure(figsize=(10,5))
        fig.add_subplot(1,1,1)
        plt.grid(True)
        sns.set_style('darkgrid')
        plt.title("Root Mean Squared Error of All Models")
        print(self.rmses)    
        plt.bar(self.names,self.rmses)
        plt.savefig('graphs/all_rmse.png')
        plt.show()

    def savePickle(self):
        print('--- Save Pickle Files')
        df = pd.read_csv("./kidney_disease.csv")
        df.drop('id', axis=1, inplace=True)
        # Strip whitespace and replace tab characters and '?' with NaN
        df = df.applymap(lambda x: str(x).strip().replace('\t', '').replace('?', '') if isinstance(x, str) else x)

        # Convert valid columns to numeric where possible
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='ignore')  # 'ignore' skips strings; use 'coerce' to turn invalids into NaN

        # Now replace any remaining '?' or non-numeric values
        df.replace('?', pd.NA, inplace=True)
        df.fillna(0, inplace=True)  # Or use df.dropna() if you prefer to remove them
        # Map categorical columns (example)
        cat_cols = ['rbc', 'pc', 'pcc', 'ba', 'htn', 'dm', 'cad', 'appet', \
                    'pe', 'ane', 'classification']
        for col in cat_cols:
            df[col] = LabelEncoder().fit_transform(df[col].astype(str))

        print('--- Column List ---')
        print(df.drop(columns=['classification']).columns.tolist())

        # Select features and target
        X = df.drop(columns=['classification'])  # All features
        y = df['classification']                # Target column

        # Split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # Train model
        model = RandomForestClassifier()
        model.fit(X_train_scaled, y_train)

        # Save model and scaler
        joblib.dump(model, 'model.pkl')
        joblib.dump(scaler, 'scaler.pkl')

        # Evaluate
        y_pred = model.predict(X_test_scaled)
        print(classification_report(y_test, y_pred))

    def minMaxValues(self):
        data = ['age', 'blood_pressure', 'specific_gravity', 'albumin', 'sugar', \
                'blood_glucose_random', 'blood_urea', 'serum_creatinine', 'sodium', \
                    'potassium', 'haemoglobin', 'packed_cell_volume', \
                        'white_blood_cell_count', 'red_blood_cell_count']
        for d in data:
            print(d, self.df[d].min(), self.df[d].max())

    def modelPrediction(self,data):
        self.df=pd.read_csv('./kidney_disease.csv')
        self.df.drop('id', axis = 1, inplace = True)
        cat_cols = ['rbc', 'pc', 'pcc', 'ba', 'htn', 'dm', 'cad', 'appet', \
                    'pe', 'ane', 'classification']
        le = LabelEncoder()
        for col in cat_cols:
            self.df[col] = le.fit_transform(self.df[col])
        ind_col = [col for col in self.df.columns if col != 'class']
        dep_col = 'class'
        X = self.df[ind_col]
        y = self.df[dep_col]
        # splitting data intp training and test set
        self.X_train, self.X_test, self.y_train, self.y_test = \
            train_test_split(X, y, test_size = 0.30, random_state = 0)
        model = GradientBoostingClassifier()
        model.fit(self.X_train, self.y_train)
        pred = model.predict(data)
        acc = accuracy_score(self.y_test, pred) * 100
        y_probs = model.predict_proba(self.X_test)[:, 1]
        return pred, acc, y_probs

obj = CkdML()
obj.readDataset()
obj.understandingDataset()
obj.statisticalAnalysis()
obj.columnConversionNumeric()
obj.extractCatNumFeatures()
obj.distributionAnalysisNumeric()
obj.distributionAnalysisCategorical()
obj.findUniqueValues()
obj.replaceMissingValues()
obj.checkNullValues()
obj.replaceNullValues()
obj.splitDataset()
obj.modelTraining()
obj.comparativeAnalysis()
obj.allConfusionMatrixDisplay()
obj.allRocCurves()
obj.allRootMeanSquaredErrors()
obj.savePickle()
obj.minMaxValues()