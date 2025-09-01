#Project 2
#Neural Networks

#(Install and) load the following libraries
library(caret) #For confusionMatrix(), training ML models, and more
library(neuralnet) #For neuralnet() function
library(dplyr) #For some data manipulation and ggplot
library(pROC)  #For ROC curve and estimating the area under the ROC curve
library(fastDummies) #To create dummy variable (one hot encoding)
library(janitor)



#Download the following dataset and load/save it as 'airbnb'
airbnb = read.csv("AirbnbListings.csv", sep = ",", stringsAsFactors = TRUE, na.strings = c("","NA"))
str(airbnb)
summary(airbnb)

#change 0 to NULL
airbnb$avg_rating[airbnb$avg_rating==0] = NA

#Check for columns/variables with missing values
sapply(airbnb, function(x){sum(is.na(x))})

#what fraction is missing?
sum(is.na(airbnb$bedrooms))/nrow(airbnb)
sum(is.na(airbnb$host_acceptance_rate))/nrow(airbnb)
sum(is.na(airbnb$room_type))/nrow(airbnb)
sum(is.na(airbnb$avg_rating))/nrow(airbnb)

#Remove variables that we will not use 
airbnb = 
  airbnb %>% select(-c(listing_id, host_acceptance_rate, host_since, superhost, bedrooms))

#replacing NULL values
MissingaRating = which(is.na(airbnb$avg_rating))
airbnb$avg_rating[MissingaRating] = mean(airbnb$avg_rating, na.rm = T)  #replace nulls with avg
sum(is.na(airbnb$avg_rating))

MissingRoomType = which(is.na(airbnb$room_type))
airbnb$room_type[MissingRoomType] = names(which.max(table(airbnb$room_type))) #replace nulls with mode
sum(is.na(airbnb$room_type))


#Create dummy variables for each level of the categorical variables of interest,
# and remove the columns used to generate the dummy columns, and first dummy of each variable
airbnb_dummies = dummy_cols(airbnb, select_columns = c('neighborhood','room_type', "bathrooms"),
                             remove_selected_columns = T,
                             remove_first_dummy = T)

#Remove spaces from variable names
airbnb_dummies <- clean_names(airbnb_dummies)

#Data splitting into training and test (70%:30%)
set.seed(123)  # Set a seed for reproducibility
index = sample(nrow(airbnb_dummies),0.7*nrow(airbnb_dummies)) 

train_data = airbnb_dummies[index, ]
test_data = airbnb_dummies[-index, ]



#Neural networks work best when the predictors are scaled.
#The most common scaling for neuralnets are min-max normalization (values will be between 0 and 1).
#Since the neuralnet() function doesn't have an option to automatically do that, 
# we will scale the predictors ourselves. 
#The first column (target variable: price) doesn't need to be scaled
#Remember that this variable is categorical by nature. price: Yes or No!

#We are using preProcess function from "caret" package, using "range" (min-max normalization) method
#Again, we are using train information to scale test data!
#NOTE: Predictors that are not numeric are ignored in the calculations of preProcess function
scale_vals = preProcess(train_data, method="range") 
train_data_s = predict(scale_vals, train_data)
test_data_s = predict(scale_vals, test_data)


#3. Neural Network Model
#We use function neuralnet() from the package 'neuralnet' to run the model

#A simple neural network: 1 layer with two hidden neurons
#By default, the function uses "rprop+", the Resilient Backpropogation algorithm.
#RPROP is a fast algorithm and doesn't require as much tuning as classic backpropagation.
NN1 = neuralnet(price ~.,
                data=train_data_s,
                linear.output = FALSE,
                hidden=2)

plot(NN1) #Plot of the network architecture and its weights

NN1$net.result[[1]] #Overall results: estimated probabilities of belonging to classes 0 and 1

NN1$act.fct #the activation function used in training

NN1$result.matrix #a matrix containing the error, weights, and much more


#For prediction, we use predict() or the compute() function from neuralnet package
NN_prob1 = predict(NN1,test_data_s)[,2] #probability of belonging to class "1" (stored in the 2nd column)
NN_pred1 = as.factor(ifelse(NN_prob1>0.5,1,0)) #predicted classes/labels

confusionMatrix(data = NN_pred1, 
                reference = test_data_s$price, 
                positive = "1")


#A network with 2 layers. Layer 1 with three and layer 2 with two neurons
#One can also change the algorithm to other ones such as "backprop" (the classic backpropogation).
#In doing so, we can also set a learningrate, a numeric value specifying the learning rate used by the algorithm 
#Warning: If the model does not converge, you can increase stepmax or change some of the parameters.
NN2 = neuralnet(price ~.,
                data=train_data_s,
                linear.output = FALSE,
                stepmax = 1e+06,
                hidden=c(3,2)) #two layers, layer 1 with three and layer 2 with two neurons

plot(NN2)

#For prediction, we use predict() or the compute() function from neuralnet package
NN_prob2 = predict(NN2,test_data_s)[,2] #probability of belonging to class "1" (stored in the 2nd column)
NN_pred2 = as.factor(ifelse(NN_prob2>0.5,1,0)) #predicted classes/labels

confusionMatrix(data = NN_pred2, 
                reference = test_data_s$price, 
                positive = "1")


#Using CARET Package for cross validation and parameter tuning
# caret offers many options for training neural networks: 
# https://topepo.github.io/caret/train-models-by-tag.html#neural-network
# For demonstration purposes, we use the "nnet" method
# More advanced models are based "RSNNS" and "keras" packages

# We can set our cross validation parameters using trainControl()
ctrl = trainControl(method="cv",number=10) #10-fold cross validation


# train() is a general function from caret package that can handle many methods
# Here we're training a neural network based on "nnet" package
# "nnet" trains a single layer neural network.
# we can use tuneLength to search for best size (i.e., number of neurons)
# "nnet" uses the BFGS algorithm. Its default activation function is sigmoid/logistic.
# Given that it used BFGS, there's no option to tune learning rate (not applicable).
# But we can tune the weight decay (regularization) parameter, as seen in the NN_caret2 model. 
set.seed(123)
NN_caret1 = train(
  price ~ .,
  data = train_data_s,
  method = "nnet", 
  trControl = ctrl,
  tuneLength = 5, #searching over five different size values
  trace = FALSE) #this last parameter disables printing outputs during training


NN_caret1


#Note: When using the train() function from "caret" package, 
#the model automatically chooses the best tuned model to use in prediction
#To get the predicted probability of belonging to each class/category
caret_prob1 = predict(NN_caret1, test_data_s, type="prob")[,2]

#To get the predicted class/category for each data in test
caret_pred1 = predict(NN_caret1, test_data_s)

confusionMatrix(data = caret_pred1, 
                reference = test_data_s$price, 
                positive = "1")


#In search of the best set of hyperparameters, we can customize a grid search
#This is used to repalce the automatic search using tuneLengh parameter
#Size is the number of neurons for the hidden layer (nnet trains a single-layer network)
myGrid = expand.grid(size = c(1,2,3,4,5,6),
                     decay = c(0.0001,0.001,0.01,0.1))

set.seed(123)
NN_caret2 = train(
  price ~ .,
  data = train_data_s,
  method = "nnet", 
  trControl = ctrl,
  tuneGrid = myGrid,
  trace=FALSE) #this last parameter disables printing outputs during training

NN_caret2

caret_prob2 = predict(NN_caret2, test_data_s, type="prob")[,2] #to use for ROC curve
caret_pred2 = predict(NN_caret2, test_data_s)

confusionMatrix(data = caret_pred2, 
                reference = test_data_s$price, 
                positive = "1")

#Comparing models:
#NN1: a model trained using neuralet with 1 layer and two hidden neurons (rprop+)
#NN2: a model trained using neuralet with 2 layers, with three and two hidden neurons (backprop)
#NN_caret1: best tuned model based on 10-fold CV using nnet package and default grid search
#NN_caret2: best tuned model based on 10-fold CV using nnet package and customized grid search


#Using plot.roc() and auc() functions from "pROC" package:
#Plot the ROC curve for model_1 and then add/overlay the ROC curve for model_2 on top of the first one
plot.roc(test_data_s$price,NN_prob1,legacy.axes=T)
plot.roc(test_data_s$price,NN_prob2,add=TRUE,col="red",lty=2)
plot.roc(test_data_s$price,caret_prob1,add=TRUE,col="blue",lty=3)
plot.roc(test_data_s$price,caret_prob2,add=TRUE,col="darkgreen",lty=4)

#legend("bottomright",legend=c("SVM (linear)","SVM (radial)-e1071","SVM (radial)-caret"),
#       col=c("black","red","blue"),lty=c(1,2,3),cex=0.75)

#Given that it might be difficult to compare models based on ROC curves,
# we should calculate the Area Under the Curve (AUC) to find the best classifier 

auc(test_data_s$price,NN_prob1)
auc(test_data_s$price,NN_prob2)
auc(test_data_s$price,caret_prob1)
auc(test_data_s$price,caret_prob2)

