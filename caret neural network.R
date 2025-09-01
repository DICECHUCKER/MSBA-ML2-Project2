library(caret) #For confusionMatrix(), training ML models, and more
library(neuralnet) #For neuralnet() function
library(dplyr) #For some data manipulation and ggplot
library(fastDummies) #To create dummy variable (one hot encoding)
library(sigmoid) 
library(tidyr)
library(lubridate)
#Load the data and look at the summary statistics
airbnb = read.csv('AirbnbListings.csv')
str(airbnb)
summary(airbnb)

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
  select(-c(listing_id,host_since,Type ))

# Check for columns with slashes in column names
columns_with_slashes <- grep("/", names(final_data), value = TRUE)

# Print the result
print(columns_with_slashes)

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
#2 columns have missing values looking at the proportion missing
sum(is.na(train_data$host_acceptance_rate))/nrow(train_data)
sum(is.na(test_data$host_acceptance_rate))/nrow(test_data)

sum(is.na(train_data$bedrooms))/nrow(train_data)
sum(is.na(test_data$bedrooms))/nrow(test_data)

#For both we will use the average to fill in the NA. Removing them would remove
#between 12%-15% of the data 
train_data[is.na(train_data$host_acceptance_rate),'host_acceptance_rate'] = mean(train_data$host_acceptance_rate,na.rm=TRUE) 
test_data[is.na(test_data$host_acceptance_rate),'host_acceptance_rate'] = mean(train_data$host_acceptance_rate,na.rm=TRUE)

train_data[is.na(train_data$bedrooms),'bedrooms'] = mean(train_data$bedrooms,na.rm=TRUE) 
test_data[is.na(test_data$bedrooms),'bedrooms'] = mean(train_data$bedrooms,na.rm=TRUE)
#Check that all missing values are taken care of
sum(is.na(train_data$host_acceptance_rate))
sum(is.na(train_data$bedrooms))
sum(is.na(test_data$host_acceptance_rate))
sum(is.na(test_data$bedrooms))

#Scale the data
scale_vals = preProcess(train_data, method="range")
train_data_s = predict(scale_vals, train_data)
test_data_s = predict(scale_vals, test_data)

#######Model 1 with Caret and nnet#################
#Model 1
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

#predicted values for test data (these will be between 0 and 1)
pred2 = predict(NN2, test_data_s)

#Scaling back predicted values to the actual scale of price
pred2_acts = pred2*(max(train_data$price)-min(train_data$price))+min(train_data$price)

plot(test_data$price,pred2_acts,xlab="Price",ylab="Predicted Price",main="Model 1")
postResample(pred2_acts,test_data$price) #Model 1
