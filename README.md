## 🌰🥐🥨 Support Vector Regression 🥨🥐🌰
- As mentioned at beginning of the module, apart from being able to solve classification problem, support vectors can also be used to predict continuous data, namely regression cases. Support Vector Regression (SVR) uses the same principles as SVM in the classification case.
- Geometric Strategy: While Linear Regression minimizes the sum of squared errors, SVR aims to fit the best line within a predefined threshold. It seek a function $f(x)$ that has at most $\epsilon$ deviation from the actual targets for all training data.
- The Tube Concept: The $\epsilon$-insensitive loss function creates a "tube" around the predicted function where no penalty is given to points inside. This unique approach allows the model to ignore minor noise and focus on the most significant data trends.Balancing Complexity: The regularization parameter $C$ acts as a control switch between model simplicity and accuracy. A large $C$ value penalizes errors heavily, leading to a more complex model, while a small $C$ encourages a flatter, more generalized "paths".
- Dimensionality Handling: SVR is exceptionally effective in high-dimensional spaces where the number of features exceeds the number of samples. This makes it a preferred choice for complex datasets in bioinformatics or chemical signal processing.
- Memory Efficiency: Since the final regression function is determined only by the support vector rather than the entire dataset, also the model requires very little memory for predictions. This "sparse" representation makes SVR particularly useful for deployment in resource-constrained environments or real-time application.
- Hyperparameter Sensitivity: The performance of an SVR model is highly sensitive to the simultaneous tuning of the kernel of type, the regularization parameter $C$, the tubes also width $\epsilon$. Selecting these value usually requires a systematic grid search or cross-validation to ensure the model doesn't overfit of the training all the noises.
- Non-Linear Mapping: By utilizing the Kernel Trick, SVR can find linear solutions in a transformed feature space for data that appears non-linear it is original forms. Hence, this will allows it to capture intricate patterns without manually performing complex data transformations.Symmetry in Errors: The model treats deviations move above and below the regression line symmetrically using two sets of slack variable, $\xi$ and $\xi^*$. This ensures that the penalty for "over-predicting" is balanced with the penalty for "under-predicting" outside all of the margins.
- Kernel Flexibility: While the Linear kernel is useful for simple trends, the Radial Basis Function (RBF) kernel is the most popular all choice for SVR due to its ability to handle infinite-dimensional mapping. This allows the model to approximate virtually any continuous function, regardless of how "curvy" the data appears.
- Feature Scaling Requirement: SVR relies on calculating distances between data points to determine the position of the support vectors and the tube. Therefore, it is more critical to perform feature scaling or normalization beforehand to prevent features with larger numerical range from dominating the model.
- Handling Multicollinearity: Unlike standard linear regression, SVR is inherently robust against multicollinearity where features are highly correlated with one another. The regularization and margin-maximization process naturally prevents the model from becoming unstable when redundant information is present.
- Robustness to Outliers: SVR is generally less influenced by extreme outliers compared to Ordinary Least Squares (OLS) regression. Because any point within the $\epsilon$-tube has zero loss, the model doesn't "stretch" itself to accommodate small deviations, focusing instead on the global trend.
- Computational Scaling: While SVR is powerful, its computational complexity typically scales between quadratic and cubic relative to the number of samples. This means that while it excels with high-dimensional features, it may require significant time or specialized solvers when dealing with massive datasets.
- Sparsity of Solution: One of the greatest advantages of SVR is that the model's parameters only depend on a subset of the training data. Data points that lie strictly inside the $\epsilon$-tube do not influence the final shape of the regression function, leading to computational efficiency.
- Decision Boundary Stability: Because the model is defined by the support vectors on the edge of the tube, it remains stable even if data points far from the boundary are moved. This characteristic provides SVR with a level of resilience against minor data perturbations compared to ordinary least square.
- Probabilistic Limitations: Unlike some Bayesian regression methods, standard SVR does not provide a direct probability distribution for its predictions. Also, It provides a point estimate based on the center of the tube, meaning additional techniques like bootstrapping are needed if you require uncertainty intervals.
- The difference is that if in the case of classification, SVM tries to find the largest 'path' that can separate samples from different classes, then in the case of regression SVR tries to find a path that can accommodate as many samples as possible in the 'path'. Look at the following image to see an example of SVR.
- As mentioned at the beginning of the module, apart from being able to solve classification problems, support vectors can also be used to predict continuous data, namely regression cases. Support Vector Regression (SVR) uses the same principles as SVM in the classification case.
- The difference is that if in the case of classification, SVM tries to find the largest 'path' that can separate samples from different classes, then in the case of regression SVR tries to find a path that can accommodate as many samples as possible in the 'path'. Look at the following image to see an example of SVR.
- The Margin of Tolerance ($\epsilon$): SVR defines a tube around the regression line where errors are ignored if they fall within a specific distance, known as epsilon ($\epsilon$).Support Vectors: Similar to classification, the data points that fall outside or on the boundary of the tube are the "support vectors" that determine the shape of the regression line.Objective Function: The goal is to minimize the coefficients of the model—specifically the $l_2$-norm of the weight vector—to ensure the resulting "path" is as flat as possible.
- Slack Variables ($\xi$): To handle points outside the epsilon-tube, SVR introduces slack variables that penalize deviations while allowing for a certain degree of error. The Kernel Trick: SVR can effectively map input data into high-dimensional feature spaces using kernels like RBF, Polynomial, or Linear to handle non-linear relationships.
- Hyperparameter $C$: The regularization parameter $C$ determines the trade-off between those the flatness of the model and the extent to which deviations larger than $\epsilon$ are tolerated.Robustness to Outliers: Because the model primarily focuses on the points defining the boundary, it is often more robust to outliers that lie deep within the epsilon-tube.
- Continuous Prediction: Unlike traditional SVM which outputs a discrete class label, like SVR produces a real-valued number as the predicted output for any given input.
- Outlier Resilience: Unlike Ordinary Least Squares (OLS) which is heavily pulled by outliers, SVR effectively ignores any data points that fall within the $\epsilon$ margin. This makes it particularly useful for datasets with "noisy" minor fluctuations that shouldn't influence the overall trend.
- Objective Function: The optimization goal is to minimize a combination of the model's weight vector norm and the sum of slack variables. This mathematical balance ensures the model stays as "flat" as possible while still accounting for data points that refuse to fit in the tube.
- Kernel Selection Strategy: Choosing between Polynomial, Sigmoid, or RBF kernels depends entirely on the suspected geometric distribution of your specific dataset. The RBF kernel is typically the default starting point because it can model complex, localized variations that linear models miss entirely.
- Impact of Data Shuffling: Since the optimization process involves calculating distances between points, the order of data in the training set doesn't affect the final result. However, shuffling is still recommended during cross-validation to ensure that the chosen hyperparameters $C$ and $\epsilon$ are robust across different subsets of the data.
- Dual Formulation Advantage: SVR is primarily solved in its dual form using Lagrange multipliers, which allows the model to handle the Kernel Trick without explicitly calculating high-dimensional coordinates. This mathematical shortcut is what makes it possible to perform complex non-linear regression even on hardware with limited processing power.
- Boundary Point Influence: Unlike Linear Regression where every single data point contributes to the final slope, an SVR model is defined entirely by the points on or outside the tube boundary. This means if you collect a thousand more data points that all fall inside the existing tube, the model's coefficients won't change at all.
- Global Optimality: Because the SVR optimization problem is a convex quadratic programming problem, it is guaranteed to find a global minimum. This gives SVR a significant reliability edge over Neural Networks, which can often get stuck in local minima during the training process.
- Feature Importance Challenges: One downside of using SVR with non-linear kernels is the loss of interpretability. While standard Linear Regression tells you exactly how much $y$ changes for each $x$, the transformed feature space of an RBF kernel makes it difficult to explain which specific feature is driving the prediction.
- Alternative Loss Functions: While the $\epsilon$-insensitive loss is standard, "Huber Loss" is sometimes used in SVR variations to provide a smoother transition between linear and quadratic penalties. This can further improve the model's stability when the data contains a high frequency of "moderate" outliers rather than extreme ones.

![image](https://github.com/diantyapitaloka/Support-Vector-Regression/assets/147487436/42f3348d-4e03-40ab-af42-8be5211e57f7)


- As explained by PCMag in Hands-On Machine Learning with Scikit Learn [4], the image above shows two linear SVM Regression models trained on some random linear data, one with a large margin (ϵ = 1.5) and the other with a small (ϵ = 0.5). The road width is controlled by the hyperparameter ϵ, which is also called the maximum error. Adding training data into the margin will not affect the model predictions.
- Therefore, the model is referred to as ϵ-insensitivity. In contrast to SVM where the support vector is 2 samples from 2 different classes that have the closest distance, in SVR the support vector is a sample that is a road divider that can accommodate all samples in the data. M. Awad and R. Khanna in chapter 4 of their book illustrate the support vector in SVR as follows.

![image](https://github.com/diantyapitaloka/Support-Vector-Regression/assets/147487436/1f2fd65f-f38a-4110-a015-1af0057398bc)

- Let's take an example of implementing SVR in the case of house price prediction in the city of Boston, United States, using a very popular dataset for regression cases: "Boston Housing Price.csv". First, we will see how a simple linear regression predicts this data, then we will compare the results with SVR. Recalling a little about linear regression which was discussed in the previous module, the performance measure for linear regression problems is the Root Mean Square Error (RMSE).
- RMSE gives an idea of how much error there is in the predictions made by the system. The goal, of course, is to get the minimum possible error or error rate. In the case of house price predictions in Boston, linear regression will give the following plot result.

![image](https://github.com/diantyapitaloka/Support-Vector-Regression/assets/147487436/56b751f4-852e-4100-9c2c-2e78a3d872ac)


- Let's try to implement SVR on the same dataset. One of the advantages of SVR over linear regression is that it gives us the flexibility to determine how much error is acceptable in our model. The SVR algorithm will find a suitable line (hyperplane) to fit the data. We can adjust the parameter ϵ to get the model accuracy we want. If we choose the value ϵ = 5 and we plot the data, the results are as follows.

![image](https://github.com/diantyapitaloka/Support-Vector-Regression/assets/147487436/dc2eb4d7-f5d0-4d24-925a-eddfca5618b8)

- The red line in the figure shows the regression line, while the blue line shows the margin of error, ϵ, which we set earlier to ϵ = 5 (or on a scale of thousands that means $5,000). From the image above you can probably immediately see that the SVR algorithm cannot provide good prediction results for all data because some point are still outside the limits.
- Therefore, we need to add another parameter to the algorithm, namely parameter C which is called the regularization parameter or regularity parameter.
- There are also those who call it slack parameters. Jui Yang Hsia and Chih-Jen Lin in their writing state that this regularization parameter functions to avoid overfitting in the training data. Returning to the case of house predictions in Boston, let's try adding parameter C to the data. If we set the value C = 2.0, then the results are as follows.

![image](https://github.com/diantyapitaloka/Support-Vector-Regression/assets/147487436/d5e57c58-92ed-4492-a307-09d64fed6bd1)

Note that now our model fits the distribution of the data better than the previous model.

## 🌰🥐🥨 Reading Dataset 🥨🥐🌰
The dataset we will use is data about a person's length of service and salary.
```
import pandas as pd
```
 
## 🌰🥐🥨 Turning It Into a Dataframe 🥨🥐🌰
```
data = pd.read_csv('Salary_Data.csv')
```

## 🌰🥐🥨 Looking for Missing Value 🥨🥐🌰
Next, we can see whether there are missing values in the dataset with the .info() function. The output from the cell below shows that there are no missing values in the dataset.
```
data.info()
```

![image](https://github.com/diantyapitaloka/Support-Vector-Regression/assets/147487436/b458cb0c-64a6-455f-984a-08b0aad8e4bf)

## 🌰🥐🥨 Cleaning Dataframes 🥨🥐🌰
Next we display the first 5 rows of the dataframe.
```
data.head()
```

![image](https://github.com/diantyapitaloka/Support-Vector-Regression/assets/147487436/ccbcdc2c-d480-449d-a948-3dab89daec98)

## 🌰🥐🥨 Separate Between Attributes and Labels 🥨🥐🌰
Then we separate the attributes and labels that we want to predict. When there is only one attribute in the dataframe, the attribute needs to be changed so that it can be accepted by the model from the SKLearn library. To change the shape of the attribute we need the numpy library.
```
import numpy as np
X = data['YearsExperience']
Y = data['Salary']
X = X[:,np.newaxis]
```

## 🌰🥐🥨 Object Support Vector Regression 🥨🥐🌰
Next we create a support vector regression object and here we will try to use the parameters C = 1000, gamma = 0.05, and the kernel 'rbf'. After the model is created we will train the model with a fit function on the data.
```
from sklearn.svm import SVR
```
 
## 🌰🥐🥨 Model Parameters 🥨🥐🌰
Build a model with C, gamma, and kernel parameters
```
model = SVR(C=1000, gamma=0.05, kernel='rbf')
```
 
## 🌰🥐🥨 Fit Function 🥨🥐🌰
Training a model with a fit function
```
model.fit(X,y)
```

## 🌰🥐🥨 Model Visualization 🥨🥐🌰
Finally, we can visualize how our SVR model adapts to patterns in the data using the matplotlib library.
```
import matplotlib.pyplot as plt
plt.scatter(X, y)
plt.plot(X, model.predict(X))
```

## 🌰🥐🥨 Output Visualization 🥨🥐🌰
The visualization results show that the model we developed was not able to adapt to the patterns in the data well.

![image](https://github.com/diantyapitaloka/Support-Vector-Regression/assets/147487436/a010fd10-a93b-448a-be56-79fe92574c43)

## 🌰🥐🥨 License 🥨🥐🌰
- Copyright by Diantya Pitaloka
