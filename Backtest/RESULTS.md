# Honest backtest of the "Producto" model

Script: `Backtest/backtest.py` · Data: `DatosH.csv` (496 S&P 500 stocks with full
history, 2016-01-04 to 2018-03-26) · Outputs: `Backtest/results/`

![Books](results/books.png)

## How the comparison works

Each **book** follows the model's daily calls on every stock. Each stock gets 1/496
of the capital. If the model says the stock will go up tomorrow, that slot holds
the stock from today's close to tomorrow's close. Otherwise it sits in cash at 0%.
Trading costs are 5 basis points (0.05%) on every buy or sell. The benchmark is an
equal-weight book that is always fully invested ("buy & hold"). Each book is also
compared with 500 random books invested in each stock the same share of the time.

- **Original method (leaky):** exact replica of `Producto (Real).ipynb`. The signal
  for day *d* uses that day's own closing price.
- **Same model, honest:** same features (windows up to 250 days), same XGBoost, same
  249-day training window. The decision for day *d+1* uses only prices up to day *d*.
  Long if the predicted price is above today's close.
- **Test 2** uses windows of at most 60 days, which frees enough history for a full
  year of testing. The model is retrained every 5 days. *Price target* predicts the
  next price, as the original does. *Return target* predicts the next day's return
  from scale-free features, and goes long if it is above 0.

## Results

| Test | Book | Total return | Sharpe | Max drawdown | Days invested | Direction right |
|---|---|---:|---:|---:|---:|---:|
| 1: last 59 days | Buy & hold | −3.4% | −0.76 | −9.8% | 100% | – |
| | Original method (leaky), net | **+26.2%** | **14.61** | −0.2% | 52% | **74.2%** |
| | Same model, honest, net | −4.9% | −1.96 | −6.5% | 44% | 48.4% |
| 2: ~1 year (252 days) | Buy & hold | **+13.6%** | **1.25** | −9.8% | 100% | – |
| | Honest, price target, net | +2.7% | 0.46 | −5.5% | 42% | 50.0% |
| | Honest, return target, net | +3.9% | 0.66 | −5.4% | 55% | 50.8% |

On the average day, 51% of stocks rose in test 1 and 53% in test 2. All books, with
returns before costs, are in `results/summary.csv`.

## What it shows

1. **The original result comes from the leak.** Getting the direction right 74% of
   the time across 496 stocks, with a Sharpe of 14.6 and a 0.2% maximum drawdown,
   is not possible from public price history alone. The flat parts of the orange
   curve are the days it "knew" the price would fall.
2. **Without the leak, the same model loses money.** Over the same 59 days it does
   worse than buy & hold, and worse than every one of the 500 random books invested
   as often.
3. **Over a year, the model barely matters.** Its calls are right 50–51% of the
   time, about the same as always saying "up" (53%). Before costs, the return-target
   book beat the random books (8.6% vs about 7.5% expected at 55% invested). But it
   trades about 35% of the book every day. At 5 bp per trade that costs roughly
   4–5% a year, which wipes out the edge. After costs, both books are below a random
   book invested equally often (t-statistics of −3.6 and −6.3) and far below buy &
   hold.
4. **The lower drawdowns are not skill.** They come from being in cash about half
   the time, which a random book invested as often also gets.

## Caveats

- Only one market regime, March 2017 to March 2018, including the February 2018
  sell-off. That's a short sample.
- The stock list is the S&P 500 as of 2018, so stocks that dropped out earlier are
  missing. This flatters every book, including buy & hold.
- The random books treat each stock-day independently. That understates how much
  results really vary, so the 99th-percentile result before costs is weaker evidence
  than it looks.
