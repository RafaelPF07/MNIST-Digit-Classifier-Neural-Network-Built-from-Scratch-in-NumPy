import numpy as np
import tkinter as tk
import matplotlib.pyplot as plt

def load_MNIST_images(filepath):
    """
    purpose: 
    converts the MNIST images from binary into an array that the model can use

    inputs:
    the filepath to the MNIST image file

    outputs:
    the converted file which is in the format of a numpy arry of shape (number of images, 784)
    values in this will also be normalised from range [0, 255] to [0, 1]
    """

    #open file and read data as unsigned 8-bit integers
    with open(filepath, "rb") as f:
        image_data = np.fromfile(f, dtype=np.uint8)

    #remove the first 16 bytes of the file which contains metadata which we dont need
    pixels = image_data[16:]

    #caculates number of rows in the file
    rows = len(pixels)//784

    #reshapes the file in the form of an array where the shape is (rows, 784)
    images = image_data[16:].reshape(rows, 784)

    #normalises the pixel values to values [0, 1]
    images = images/255

    #returns the array
    return images

def load_MNIST_labels(filepath):
    """
    purpose:
    converts the MNIST labels from binary into an array that the model can use

    inputs:
    filepath of the MNIST label file

    outputs:
    converted array of the labels
    """

    #open file and read data as unsigned 8-bit integers
    with open(filepath, "rb") as f:
        image_data = np.fromfile(f, dtype=np.uint8)

    #removes the first 8 bytes of the file which contain the metadata of the image
    labels = image_data[8:]

    #returns array of labels
    return labels

def one_hot_encoding(labels_array):
    """
    purpose:
    converts the array of MINST labels into a one-hot format
    eg. [2] converts to [0, 0, 1, 0, 0, 0, 0, 0, 0, 0]
    this is used to calculate the loss of the prediction
    """

    #calculates number of labels in the array
    num_labels = len(labels_array)

    #this is the number of classes the value can be 0 - 9
    num_classes = 10

    #creates an array of zeros of the shape (number of labels, 10)
    one_hot_array = np.zeros((num_labels, num_classes))

    #goes through each line and sets corresponding value in the onehot array to 1
    for i in range(num_labels):
        digit = labels_array[i]
        one_hot_array[i][digit] = 1
    
    #returns onehot array
    return one_hot_array

def weight_initialisation(input_layer_size, hidden_layer_size, output_layer_size):
    """
    purpose:
    creates matrix of the weights for input layer to hidden layer,
    and hidden layer to output layer.
    sets values in the arrays to small non-zero values

     inputs:
    size of input layer, hidden layer, and output layer

    outputs:
    array of weight matrix 1 and weight matrix 2
    """
    
    #creates an array of random numbers and scales them down using He initialisation to ensure stability
    weight_matrix_1 = np.random.randn(input_layer_size, hidden_layer_size) * np.sqrt(2 / input_layer_size)
    weight_matrix_2 = np.random.randn(hidden_layer_size, output_layer_size) * np.sqrt(2 / hidden_layer_size)

    #returns each array
    return weight_matrix_1, weight_matrix_2

def bias_initialisation(hidden_layer_size, output_layer_size):
    """
    purpose:
    initialises biases for hidden layer and output layer
    sets all values to zero

    inputs:
    hidden layer size and output layer size

    outputs:
    bias matrix 1 and 2
    """

    #creates an array of zeros of size (1, hidden layer) and (1, output layer)
    bias_matrix_1 = np.zeros((1, hidden_layer_size))
    bias_matrix_2 = np.zeros((1, output_layer_size))

    #returns each array
    return bias_matrix_1, bias_matrix_2

def relu(input):
    """
    purpose:
    calculates the reLU of the hidden layer weighted sum, this will set values below zero to zero
    and returns values above zero as normal

    inputs:
    hidden layer weighted sum

    outputs:
    reLU array
    """

    #if zero is bigger return zero and if bigger than zero return the input
    return np.maximum(0, input)

def softmax(input):
    """
    purpose
    calculates softmax of the output layer weighted sum
    finds the exponential of each value and then divides by the total sum
    creates a probability distribution of sum = 1

    inputs
    output layer weighted sum

    outputs:
    softmax probability distribution
    """

    #subtracts largest value from each line to increase stability
    input = input - np.max(input, axis=1, keepdims=True)
    
    #calculates exponential
    exp_input = np.exp(input)
    
    #divides exponential by sum of exponential inputs
    prob_dist = exp_input / np.sum(exp_input, axis=1, keepdims=True)

    #returns the probability distribution
    return prob_dist

def forward_propagation(MNIST_image, weight_matrix_1, bias_matrix_1, weight_matrix_2, bias_matrix_2):
    """
    purpose:
    calculates the hidden layer weighted sum and activation
    calculates the output layer weighted sum and softmax
    weitghted sum calculated: weighted sum = input * weight + bias

    inputs:
    MNIST images
    biases and weights for each layer

    outputs:
    hidden layer weighted sum and activation and output layer weighted sum and softmax probabilities
    """

    #calculates weighted sum of hidden layer
    hidden_layer_weighted_sum = MNIST_image @ weight_matrix_1 + bias_matrix_1

    #applies relu
    hidden_layer_activation = relu(hidden_layer_weighted_sum)

    #output layer weighted sum calculated
    output_layer_weighted_sum = hidden_layer_activation @ weight_matrix_2 + bias_matrix_2

    #applies softmax
    output_probabilities = softmax(output_layer_weighted_sum)

    #returns all variables
    return hidden_layer_weighted_sum, hidden_layer_activation, output_layer_weighted_sum, output_probabilities

def cross_entropy_loss(output_probabilities, true_one_hot_labels):
    """
    purpose:
    calculates the loss/error of the prediction made in the forward propagation module

    inputs:
    the probabilities the forward propagation algorithm outputted
    the one-hot labels that represent the true value of each image

    outputs:
    the loss/error value
    """

    #this is minimum probability that the loss functino will take, 0 is not allowed because log(0) is undefined
    minimum_probability = 1e-12

    #this clips the probability so they are in the range [1e-12, 1 - 1e-12]
    #the max value is 1-1e-12 to ensure stable training
    safe_probabilities = np.clip(
        output_probabilities, 
        minimum_probability, 
        1-minimum_probability
    )

    #calculates cross entropy by mujltiplying the one-hot labels by the log of the probability 
    #this finds the difference between probability distribution and actual value
    #divides by number of samples to average out the loss per image
    cross_entropy_loss_value = -np.sum(
        true_one_hot_labels * np.log(safe_probabilities)
    )/true_one_hot_labels.shape[0]

    #returns loss value
    return cross_entropy_loss_value

def relu_derivative(hidden_layer_weighted_sum):
    """
    purpose:
    finds the derivative of the ReLU function
    used to find the gradient to update the weights and biases in training

    inputs:
    hidden layer weighted sum

    outputs:
    relu derivative
    """

    #returns 1 when the input is positive and 0 otherwise
    derivative = (hidden_layer_weighted_sum > 0).astype(float)

    #returns the relu derivative
    return derivative

def backpropagation(
        input_images, 
        true_one_hot_labels, 
        hidden_layer_weighted_sum, 
        hidden_layer_activation, 
        output_probabilities, 
        weight_matrix_2
):
    """
    purpose:
    calculates the gradients of the loss of the model in respect to the weights and biases of the network
    used in the bias update function to update the hyperparameters of the network in training

    inputs:
    MNIST images
    one-hot labels
    hidden layer weighted sum and activation
    output leyer activation and probabilites
    weight matrix 2 - the weights between the hidden layer and output layer

    outputs:
    gradient array of weights and biases
    """

    #number of images in batch
    number_of_images = input_images.shape[0]

    #calculates difference between probabilites and true labels
    output_layer_error = output_probabilities - true_one_hot_labels

    #calculates gradient of second weight matrix
    #hidden_layer_activation.T transpose for correct shapes for matrix multiplication
    gradient_weight_matrix_2 = (
        hidden_layer_activation.T @ output_layer_error 
    )/number_of_images

    #calculates gradient for second bias matrix by summing the output layer error and averaging by number of images
    gradient_bias_matrix_2 = (
        np.sum(output_layer_error, axis=0, keepdims=True)
    )/number_of_images

    #calculate hidden layer error
    #transpose for correct array shape for matrix multiplication
    hidden_layer_error = output_layer_error@weight_matrix_2.T

    #calculate hidden layer weighted sum error
    hidden_layer_weighted_sum_error = (
        hidden_layer_error * relu_derivative(hidden_layer_weighted_sum)
    )

    #calculate gradient for first weight matrix
    gradient_weight_matrix_1 = (
        input_images.T @ hidden_layer_weighted_sum_error
    )/number_of_images

    #calculate gradient for first bias matrix
    gradient_bias_matrix_1 = (
        np.sum(hidden_layer_weighted_sum_error, axis=0, keepdims=True)
    )/number_of_images

    #returns all gradient arrays for the weights and biases
    return gradient_weight_matrix_1, gradient_bias_matrix_1, gradient_weight_matrix_2, gradient_bias_matrix_2

def parameter_update(
        weight_matrix_1, 
        bias_matrix_1, 
        weight_matrix_2, 
        bias_matrix_2, 
        gradient_weight_matrix_1, 
        gradient_bias_matrix_1, 
        gradient_weight_matrix_2, 
        gradient_bias_matrix_2,
        learning_rate
):
    """
    purpose:
    upadate the weights and biases of the neural netowrk after forward propagation and backpropagation during training
    uses the gradients calculated in the backpropagation function

    inputs:
    weight and bias matrices of the network
    gradients of the weight and bias matrices found in backpropagaton
    learning rate value (how much the model changes each epoch)
    """

    #calculates the new weight annd bias matrices for the hidden layer
    #subtracts the gradient from the matrix, after applying the learning rate to ensure stability
    updated_weight_matrix_1 = weight_matrix_1 - (learning_rate*gradient_weight_matrix_1)
    updated_bias_matrix_1 = bias_matrix_1 - (learning_rate*gradient_bias_matrix_1)
    
    #calculates the new weight annd bias matrices for the output layer
    #subtracts the gradient from the matrix, after applying the learning rate to ensure stability
    updated_weight_matrix_2 = weight_matrix_2 - (learning_rate*gradient_weight_matrix_2)
    updated_bias_matrix_2 = bias_matrix_2 - (learning_rate*gradient_bias_matrix_2)

    #returns new weights and biases
    return updated_weight_matrix_1, updated_bias_matrix_1, updated_weight_matrix_2, updated_bias_matrix_2

def calculate_accuracy(one_hot_labels, output_probabilites):
    """
    purpose:
    calculate the accuracy of the model during training and during testing

    inputs:
    true one-hot labels and the output probabilites

    outputs:
    accuracy of model
    """

    #finds which value the one-hot label represents
    true_label = np.argmax(one_hot_labels, axis=1)

    #finds which value the probability distribution represents
    predicted_label = np.argmax(output_probabilites, axis=1)

    #starting correct numbner of predictions 0
    number_correct_predictions = 0

    #calculates accuracy by adding up all of the correct predictions and dividing by total number of images
    for i in range(len(true_label)):
        if true_label[i] == predicted_label[i]:
            number_correct_predictions = number_correct_predictions + 1
    accuracy = number_correct_predictions/len(true_label)

    #returns accuracy
    return accuracy

def confusion_matrix(true_labels, output_probabilites):
    """
    purpose:
    creates a confusion matrix where rows represent true values and columns represent guesses
    leading diagonal represents correct guesses

    inputs:
    true labels and output probabilities

    outputs:
    confusion matrix
    """

    #finds the value that the probability distribution represents
    predicted_label = np.argmax(output_probabilites, axis=1)

    #creates empty confusion matrix
    confusion_matrix = np.zeros((10, 10), dtype=int)

    #fill matrix
    for i in range(len(true_labels)):

        #get the label for specific image
        actual = true_labels[i]

        #get prediction for specific image
        predicted = predicted_label[i]

        #adds 1 where row = actual value and column = predicted value
        confusion_matrix[actual][predicted] += 1

    #returns matrix
    return confusion_matrix

def accuracy_per_value(confusion_matrix):
    """
    purpose:
    calculate the accuracy per value using the confusion matrix

    inputs:
    confusion matrix

    outputs:
    accuracy for each value
    """

    #creates empty array
    accuracy_per_value = []
    
    #loops through the size of the matrix
    for i in range(confusion_matrix.shape[0]):

        #looks at the leading diagonal of the confusion matrix which shows the number of correct predictions
        correct = confusion_matrix[i][i]

        #adds up the values in that row
        total = np.sum(confusion_matrix[i])

        #calculates acuracy
        accuracy = correct /total

        #appends value to array
        accuracy_per_value.append(accuracy)

    #returns array
    return accuracy_per_value

def plot_graph(loss_data, accuracy_data):
    """
    purpose:
    uses the loss data and accuracy data from the training loop to
    create a graph using matplotlib showing the training progress
    and the change of the loss values and accuracy value during training

    inputs:
    loss_data and accuracy_data arrays from the training loop function

    outputs:
    matplotlib graph showing accuracy value and loss value on y axis
    and epoch number on x axis 
    """

    #creates a figure where the loss will be plotted
    figure, loss = plt.subplots()

    #plots loss value with colour blue
    loss.plot(loss_data, color="blue")

    #labels x axis as "Epoch"
    loss.set_xlabel("Epoch")

    #labels y axis as "Loss" for the loss value
    loss.set_ylabel("Loss", color="blue")

    #makes one more set of axis to plot the accuracy values
    accuracy = loss.twinx()

    #plots the accuracy data in colour red
    accuracy.plot(accuracy_data, color="red")
    
    #labels accuracy axis
    accuracy.set_ylabel("Accuracy", color="red")

    #title of graph
    plt.title("Loss value and accuracy value over time")
    
    #shows graph
    plt.show()

def training_loop(
        training_images, 
        one_hot_encoded_labels, 
        input_layer_size, 
        hidden_layer_size, 
        output_layer_size, 
        learning_rate, 
        number_of_epochs
):
    """
    purpose:
    intialises weights and biases and trains the model for a specified number of epochs

    inputs:
    MNIST image batch
    one-hot labels
    network layer sizes
    learning rate
    number of epochs of training

    outputs:
    returns final weights and biases after x number of epochs
    """

    #initialises weights of starting model
    weight_matrix_1, weight_matrix_2 = weight_initialisation(
        input_layer_size, 
        hidden_layer_size, 
        output_layer_size
    )

    #initialises biases of starting model
    bias_matrix_1, bias_matrix_2 = bias_initialisation(
        hidden_layer_size, 
        output_layer_size
    )

    #creates arrays that will be used to plot the matplotlib graph
    loss_data = []
    accuracy_data = []

    #training loop which loops for the number of epochs the user chooses
    for epoch in range(number_of_epochs):

        #finds weighted sums and actications and output probabilites by performing forward propagation
        hidden_layer_weighted_sum, hidden_layer_activation, output_layer_weighted_sum, output_probabilities = forward_propagation(
            training_images, 
            weight_matrix_1, 
            bias_matrix_1, 
            weight_matrix_2, 
            bias_matrix_2
        )

        #calculates cross-entropy loss of the output probabilities
        cross_entropy_loss_value = cross_entropy_loss(
            output_probabilities,
            one_hot_encoded_labels
        )

        #appends loss value to loss data array
        loss_data.append(cross_entropy_loss_value)

        #calculates accuracy of network
        accuracy_value = calculate_accuracy(
            one_hot_encoded_labels,
            output_probabilities
        )

        #appends accuracy value to loss data array
        accuracy_data.append(accuracy_value)

        #calculates gradients of weights and biases of network using backpropagation
        gradient_weight_matrix_1, gradient_bias_matrix_1, gradient_weight_matrix_2, gradient_bias_matrix_2 = backpropagation(
            training_images, 
            one_hot_encoded_labels, 
            hidden_layer_weighted_sum, 
            hidden_layer_activation, 
            output_probabilities, 
            weight_matrix_2
        )

        #updates weights and baises of the model and loop repeats
        weight_matrix_1, bias_matrix_1, weight_matrix_2, bias_matrix_2 = parameter_update(
            weight_matrix_1,
            bias_matrix_1, 
            weight_matrix_2,
            bias_matrix_2,
            gradient_weight_matrix_1,
            gradient_bias_matrix_1, 
            gradient_weight_matrix_2,
            gradient_bias_matrix_2,
            learning_rate
        )

        #prints the loss and accuracy of the model after a certain number of epochs
        if (epoch +1) % 5 == 0:
            print("epoch "+ str(epoch + 1) + ", loss: " + str(cross_entropy_loss_value) + " accuracy: " + str(accuracy_value))

    #plots matplotlib graph
    plot_graph(loss_data, accuracy_data)
 
    #returns final weights and biases after x number of epochs
    return weight_matrix_1, bias_matrix_1, weight_matrix_2, bias_matrix_2

def train_network(
        input_layer_size, 
        hidden_layer_size, 
        output_layer_size, 
        learning_rate, 
        number_of_epochs
):
    """
    purpose:
    loads images and labels for training and then trains the network

    inputs:
    size of input, hidden and output layers
    learning rate
    number of epochs#

    outputs:
    final weight and bias matrices
    """

    #loads the MNIST images and labels that will be used in training
    training_images = load_MNIST_images("train-images-idx3-ubyte")
    training_labels = load_MNIST_labels("train-labels-idx1-ubyte")

    #one-hot encodes the labels used in training
    one_hot_encoded_labels = one_hot_encoding(training_labels)

    #uses the images and labels and runs the training loop and calculates final weights and biases of trained model
    final_weight_matrix_1, final_bias_matrix_1, final_weight_matrix_2, final_bias_matrix_2 = training_loop(
        training_images, 
        one_hot_encoded_labels, 
        input_layer_size, 
        hidden_layer_size, 
        output_layer_size, 
        learning_rate, 
        number_of_epochs
    )

    #returns final weights and biases of trained model that will be used in testing
    return final_weight_matrix_1, final_bias_matrix_1, final_weight_matrix_2, final_bias_matrix_2

def test_final_model(
        final_weight_matrix_1,
        final_bias_matrix_1,
        final_weight_matrix_2,
        final_bias_matrix_2
):
    """
    purpose:
    tests the final model by using the weights and biases of the trained model and performing forward propagation on
    MNIST test dataset
    finds the final test loss and accuracy of trained model

    inputs:
    weights and biases of trained model

    outputs:
    prints final test loss and accuracy
    """

    #loads the MNIST images and labels that will be used in the final test 
    test_images = load_MNIST_images("t10k-images-idx3-ubyte")
    test_labels = load_MNIST_labels("t10k-labels-idx1-ubyte")
    
    #one-hot encodes the labels used in the final test
    one_hot_encoded_labels = one_hot_encoding(test_labels)

    #uses the weights and biases of trained model and performs foward propagation in test dataset
    #calculates the output probabilites of final model on test dataset
    hidden_layer_weighted_sum, hidden_layer_activation, output_layer_weighted_sum, output_probabilites = forward_propagation(
        test_images, 
        final_weight_matrix_1,
        final_bias_matrix_1,
        final_weight_matrix_2,
        final_bias_matrix_2
    )
    
    #calculates final test loss
    final_test_loss = cross_entropy_loss(output_probabilites, one_hot_encoded_labels)

    #calculates final test accuracy
    final_test_accuracy = calculate_accuracy(one_hot_encoded_labels, output_probabilites)

    #calculates final test confusion matrix
    final_test_confusion_matrix = confusion_matrix(test_labels, output_probabilites)

    #calculate final accuracy per value
    final_accuracy_per_value = accuracy_per_value(final_test_confusion_matrix)

    #prints final test loss
    print("final test loss on test dataset: ", final_test_loss)

    #prints final test accuracy
    print("final accuracy on test dataset: ", final_test_accuracy)

    #prints final test confusion matrix
    print("confusion matrix:")
    print(final_test_confusion_matrix)

    #prints accuracy per value
    for i in range(len(final_accuracy_per_value)):
        print("Digit " + str(i) + ": " + str(round((final_accuracy_per_value[i]*100), 2)) + "%")

def main():
    """
    purpose:
    prompts the user to choose if they want to test or train the model

    inputs: uesr inputs "test" or "train" in the console

    outputs: calls either the user_train_network or the load_trained_hyperparameters function
    """

    #print initial prompt
    print("would you like to train or test? ")

    #loop untill valid input is entered
    while True:
        #get user input
        train_test = input("enter \"test\" or \"train\": ")
        if train_test == "test":

            #load pretrained parameters and test on test dataset
            load_trained_parameters()
            break

        if train_test == "train":

            #trains new model
            user_train_network()
            break
        else:

            #reject invalid input
            print("input is invalid, input must be either \"test\" or \"train\"")

def load_trained_parameters():
    """
    purpose: 
    load saved parameters from memory and test them on the MNIST test dataset

    inputs:
    saved weights and biases from memory

    outputs:
    final evaluation on the MNIST test images
    """

    #loads weights from project file
    weight1 = np.load("trained_weight_matrix_1.npy")
    weight2 = np.load("trained_weight_matrix_2.npy")

    #loads biases from project file
    bias1 = np.load("trained_bias_matrix_1.npy")
    bias2 = np.load("trained_bias_matrix_2.npy")

    #tests model on the MNIST test dataset
    test_final_model(
        weight1, 
        bias1,
        weight2,
        bias2
    )

def get_learning_rate_epoch_number():
    """
    purpose:
    gets the user inputs for learning rate and epoch number for training

    inputs:
    user will input the learning rate and number of epochs

    outputs:
    the network will train and the accuracy and loss will be printed
    """

    #loops untill valid learning rate input is given
    while True:
        try:
            #prompt user to input value
            learning_rate = float(input("Enter learning rate eg. 0.01: "))

            #reject learning rate less than zero
            if learning_rate >= 0:
                break
            else:
                print("Learning rate must be a number above zero")
        except ValueError:

            #prints when value type is wrong
            print("input is invalid, input must be a float")

    #loops untill user inputs a valid number of epochs
    while True:
        try:
            #prompts user to input value
            number_of_epochs = int(input("Enter number of epochs: "))
            #number of epochs must be an integer above or equal to zero
            if number_of_epochs >= 0:
                break
            else:
                print("Number of epochs must be greater than zero")
        except ValueError:
            
            #prints when invalid data type is input
            print("Invalid input, input must be an integer")
    
    #return values
    return learning_rate, number_of_epochs

def user_train_network():
    """
    purpose:
    defines all of the variables in the network such as sizes of each layer and the learning rate
    and epoch number, wich the user will select
    then these values are used and the network is trained and tested

    inputs:
    user will input the learning rate and number of epochs

    outputs:
    the network will train and the accuracy and loss will be printed
    """

    #number of neurons in each layer
    input_layer_size = 784
    hidden_layer_size = 256
    output_layer_size = 10

    #gets user input for learning rate and number of epochs
    learning_rate, number_of_epochs = get_learning_rate_epoch_number()

    #trains network using user-selected learning rate and number of epochs
    final_weight_matrix_1, final_bias_matrix_1, final_weight_matrix_2, final_bias_matrix_2 = train_network(
        input_layer_size, 
        hidden_layer_size, 
        output_layer_size, 
        learning_rate,
        number_of_epochs
    )

    #np.save("trained_weight_matrix_1.npy", final_weight_matrix_1)
    #np.save("trained_weight_matrix_2.npy", final_weight_matrix_2)
    #np.save("trained_bias_matrix_1.npy", final_bias_matrix_1)
    #np.save("trained_bias_matrix_2.npy", final_bias_matrix_2)

    #tests final model
    test_final_model(
        final_weight_matrix_1, 
        final_bias_matrix_1, 
        final_weight_matrix_2, 
        final_bias_matrix_2)

def gui():
    """
    purpose:
    defines a simple graphical user interface which includes 2 buttons "test" and "train" which
    will run the train network or test network functions and then close the window

    inputs:
    button press "test" or "train"

    outputs:
    runs user_train_network or load_trained_parameters function        
    """

    def train():
        #closes window after button is pressed
        window.destroy()
        #calls user train network
        user_train_network()

    def test():
        #closes window after button is pressed
        window.destroy()
        #calls function load trained parameters
        load_trained_parameters()
    #create window
    window = tk.Tk()
    window.title("Neural Network")

    #make button which is called "train"
    train_button = tk.Button(window, text="Train", width=20, height=2, command=train)
    train_button.pack()

    #make button called "test"
    test_button = tk.Button(window, text="Test", width=20, height=2, command=test)
    test_button.pack()

    #start the GUI
    window.mainloop()

gui()