# Predicting Monthly Airline Passengers with an RNN

## 1. Introduction

In this project, I used a Recurrent Neural Network (RNN) to predict how many people would fly internationally the following month. I wanted to see how well the model could predict passenger numbers compared with a simple approach that uses the same month from the previous year.

## 2. Case Description

Suppose it’s the end of June 1960 and we want to estimate how many passengers will fly in July. July 1959 gives us a starting point because passenger numbers tend to follow a yearly pattern. But if more people have been flying this year, using last July’s number as the forecast could give us an estimate that’s too low.

To account for that change, I compared each month from January to June 1960 with the same month in 1959. The RNN uses those six growth values to estimate July’s growth, then applies that estimate to the July 1959 passenger count. Once the actual count for July becomes available, the model can use it to predict August.

## 3. Data Description

I used **AirPassengers**, a dataset with 144 monthly records from January 1949 to December 1960. Each value represents thousands of international airline passengers. For example, the first value is `112`, which means 112,000 passengers in January 1949.

[View the dataset on GitHub](https://github.com/vincentarelbundock/Rdatasets/blob/master/csv/datasets/AirPassengers.csv)

I kept the months in order so each prediction only used information available at the time.

| Split | Period | How I used it |
|---|---|---|
| Training | Jan 1949 to Dec 1956 | The first 18 months provide the history for the first prediction. That leaves 78 monthly targets for training. |
| Validation | Jan 1957 to Dec 1958 | I used these 24 months to choose which model weights to keep. |
| Testing | Jan 1959 to Dec 1960 | I tested the saved model on these 24 months, predicting one month at a time. |

## 4. Performance Analysis

I compared the RNN with two simple forecasts. The first uses last year’s count for the same month. The second adjusts that count using the average growth rate from the previous six months.

| Method | MAE (thousand passengers) | RMSE (thousand passengers) |
|---|---:|---:|
| Same month last year | 47.58 | 49.99 |
| Same month last year, adjusted for recent growth | 13.79 | 18.49 |
| RNN | 12.98 | 17.83 |

MAE tells us how far off a prediction was on average. RMSE gives more weight to larger errors. Over the 24 test months, the RNN’s predictions were off by about **13,000 passengers per month** on average. Adjusting for recent growth already brought the MAE down from 47.58 to 13.79 thousand. The RNN improved on that by about another 810 passengers per month.

The biggest miss came in March 1960. The RNN predicted about 467,000 passengers, while the actual count was 419,000. The model expected roughly 15% growth compared with March 1959, but the actual increase was only about 3%. In July 1960, the prediction was much closer: about 623,000 passengers compared with the actual 622,000.

## 5. Coding

I built the RNN with NumPy and used Matplotlib to plot the predictions alongside the actual passenger counts. The project notebook includes the data and can run in Google Colab without a separate CSV upload.

The model reads six monthly growth values, one at a time. At each step, it combines the current value with the hidden state from the previous month. These two lines from the notebook update that state:

```python
pre = x[:, step:step+1] @ params['U'] + states[-1] @ params['W'] + params['b']
states.append(np.tanh(pre))
```

After the sixth step, the final state is used to predict next month’s growth. I trained the model for 500 epochs and kept the weights with the lowest validation MAE.

To run the project, upload `AirPassengers_RNN_Colab.ipynb` to Google Colab and select **Runtime → Run all**. The last two code cells show the prediction for each test month and plot it against the actual passenger count.
