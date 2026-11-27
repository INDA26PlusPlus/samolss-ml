# Samolss-ml

## Project structure

### Data

The dataset was from [data](https://github.com/INDA26PlusPlus/mnist/) and is stored in ./dataset (this is not pushed)

### Results

The images from the training are store in ./results/

## Methods

The methods use are cumulative, so they build upon each other. For each run we recorded the 10000th pass through the model while trainging and recorded its error. These errors were then plotted on a graph.

### Normal

I first tested out a normal SGD without anything else

### Decaying learning rate

Secondly i applied a decay to the learning rate, which was just multiplying the learning rate by some constant at the end of each epoch, resulting in smaller steps as the model neared its final state. I tried playing around with a couple different configurations of learning rates and decays.

### Early stopping

The last method i added was early stopping. We first split the training data into training and validation data. Then in each epoch we first train the data before evaluating the model on the validation data. From the evaluation we get an accuracy that we can compare to previous accuracies, if its better than all of the previous accuracies we store the weights and biases, since those were able to produce the best model so far, then we repeat. If we pass some number of epochs with no improvements we quit and use the best model we've found as the final model.

## Results

### Normal

I only ran this one once, yet it was still one of the better results i got. [Image that hopefully loads](<./results/learning_rate_0.02__epochs_10__res_9518_of_10000(0.9518%)__decay_1.png>)
This one used a learning rate of 0.02 and ran for 10 epochs. In testing it classified 9518 out of 10000 numbers correctly for a total of 95.18%. According to the table supplied in the assignment, this appears to be good, not great.

### Decay

I played around a bit more with the decay, and managed to improve a bit upon the normal score with this technique.
Run 2, 3 and 4 achieved scores between 94.8 and 95.31% with run 4 achieving the highest score with a learning rate of 0.02 running for 10 epochs with a decay of 0.97. This result was marginally better than run 2 which only came out 2 answers short, this one with a learning rate of 0.95.

#### Run 2

[hopefully this will load](<./results/learning_rate_0.02__epochs_10__res_9529_of_10000(0.9529%)__decay_0.95.png>)

#### Run 3

[hopefully this also loads](<./results/learning_rate_0.03__epochs_10__res_9480_of_10000(0.948%)__decay_0.92.png>)

#### Run 4 (the best one)

[hopefully this also loads](<./results/learning_rate_0.02__epochs_10__res_9531_of_10000(0.9531%)__decay_0.97.png>)

### Early Stopping

I played around quite a bit with this technique but was unable to get any results on the level of the previous attempts. Most of the results went with 15 epochs instead of the requlager 10. Something I noticed was that when I used a max_no_improvements value we seemed to almost always get the best result after just 3 epochs. I finished of my experiments with higher values for the max_no_improvements which meant the function was basically disabled with the only lasting effect being that we had removed a sixth of our training data. I feel its unnecessary to show the graphs here, please explore the results if you wish to see them.

### Graphs

All graphs are present in ./results/

## Improve

Maybe try some other techniques, like CNN layer. It might also be good to try out more epoch values, since looking at the results reveals I only really used 10 and 15, which in hindsight is a bit of an oversight. :)

## Conclusion

Best result: 95.31%
Achieved with:
Learning Rate: 0.02
Decay: 0.97
Epochs: 10
