#Project 2
#Neural Networks
#Authors:  Jojo Duray & Will Salvi


#Load required libraries
library(caret) #For confusionMatrix(), training ML models, and more
library(neuralnet) #For neuralnet() function
library(dplyr) #For some data manipulation and ggplot
library(fastDummies) #To create dummy variable (one hot encoding)
library(sigmoid) #For the relu activation function
library(tidyr)
library(lubridate)

#Download the following dataset and load/save it as 'airbnb'
airbnb = read.csv("AirbnbListings.csv", sep = ",", stringsAsFactors = TRUE, na.strings = c("","NA"))
str(airbnb)
summary(airbnb)

#Check for columns/variables with missing values We will correct these after splitting test and train
sapply(airbnb, function(x){sum(is.na(x))})

#Making the bathrooms column an int and removing bath after each number
airbnb <- separate(airbnb, bathrooms, into = c("bathrooms", "Type"), sep = " ", remove = FALSE)

# Convert Number column to numeric
airbnb$bathrooms <- as.integer(airbnb$bathrooms)

#Getting a years till present to show how many years tthey have been a host
airbnb$host_since <- as.Date(airbnb$host_since, format = '%m/%d/%Y')

# Calculate the difference in years from 'Date' to the present
airbnb$YearsToPresent <- interval(airbnb$host_since, Sys.Date()) %/% years(1)

airbnb$superhost <- as.numeric(airbnb$superhost)

str(airbnb)

#converting categorical columns to numeric
airbnb_dummies= dummy_cols(airbnb, select_columns= c('neighborhood','room_type'),
                           remove_selected_columns = T,
                           remove_first_dummy = T)

#Final data that will be slit with any columns we don't want to use removed
final_data= airbnb_dummies %>%
  select(-c(listing_id,host_since,Type, room_type_NA,superhost,host_acceptance_rate))
str(final_data)

colnames(final_data) <- sub("/", "_", colnames(final_data))
colnames(final_data) <- gsub(" ", "_", colnames(final_data))


#Split the data into training and testing
set.seed(123)
index= sample(nrow(final_data),0.7*nrow(final_data))

train_data= final_data[index,]
test_data= final_data[-index,]

########Clean and preprocess the data#########

#See how many missing values are present
sapply(train_data, function(x){sum(is.na(x))})
sapply(test_data, function(x){sum(is.na(x))})

train_data[is.na(train_data$bedrooms),'bedrooms'] = mean(train_data$bedrooms,na.rm=TRUE) 
test_data[is.na(test_data$bedrooms),'bedrooms'] = mean(train_data$bedrooms,na.rm=TRUE)


#Room types have NA as well we will be dropping those for this 
train_data = na.omit(train_data)
test_data = na.omit(test_data)

sapply(train_data, function(x){sum(is.na(x))})
sapply(test_data, function(x){sum(is.na(x))})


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
############First model w/ neuralnet#####################
#Model 1:

NN1 = neuralnet(price~.,
                data=train_data_s,
                linear.output = TRUE,
                stepmax = 1e+06,
                act.fct = relu,
                hidden=5)

#The output model:
NN1
plot(NN1)
#predicted values for test data (these will be between 0 and 1)
pred1 = predict(NN1,test_data_s)

#Scaling back predicted values to the actual scale of price
pred1_acts = pred1*(max(train_data$price)-min(train_data$price))+min(train_data$price)

#######Model 2 with Caret and nnet#################
#Model 2
ctrl = trainControl(method="cv",number=10)
myGrid = expand.grid(size = seq(1,10,1),
                     decay = seq(0.01,0.2,0.04))

set.seed(123)
NN2 = train(
  price ~ ., data = train_data_s,
  linout = TRUE,
  method = "nnet", 
  tuneGrid = myGrid,
  trControl = ctrl,
  trace=FALSE)

#The output model:
NN2
plot(NN2)

#predicted values for test data (these will be between 0 and 1)
pred2 = predict(NN2, test_data_s)

#Scaling back predicted values to the actual scale of price
pred2_acts = pred2*(max(train_data$price)-min(train_data$price))+min(train_data$price)


plot(test_data$price,pred1_acts,xlab="Actual Price",ylab="Predicted Price",main="Model 1")
subtitle <- "Scatter plot of Actual vs. Predicted Prices"
title(sub = subtitle, col.main = "blue", font.main = 2, cex.main = 1.2)

plot(test_data$price,pred2_acts,xlab="Actual Price",ylab="Predicted Price",main="Model 2")
subtitle <- "Scatter plot of Actual vs. Predicted Prices"
title(sub = subtitle, col.main = "blue", font.main = 2, cex.main = 1.2)

postResample(pred1_acts,test_data$price) #Model 1
postResample(pred2_acts,test_data$price) #Model 2


#regression model on the dataset 
regress_model = lm(price ~ ., data = train_data)
summary(regress_model)
test_data$y_predict12 <- predict(regress_model, newdata = test_data_s)
test_y_pred12 <- test_data$y_predict12
test_y_pred12
print(test_data$y_predict12)

ggplot(data= test_data, aes(x= price, y = y_predict12)) +
  geom_point(colour = "#0c4c8a") +
  geom_abline( intercept = 0, slope = 1, colour = "black") +
  labs(
    subtitle = "Model 12",
    title = "Training Performance",
    x = "Actual Rentals",
    y = "Predicted Rentals"
  )+
  theme_linedraw()+
  theme(panel.grid = element_line(color = "#666666",
                                  linewidth = 0.65,
                                  linetype = 4))

#Data analysis
ggplot(airbnb, aes(y= price, x=host_total_listings, color = price)) +
  geom_point() +
  scale_color_gradient(low = "blue", high = "red") +
  labs(title = "Scatter Plot with Price Color")
str(airbnb)
