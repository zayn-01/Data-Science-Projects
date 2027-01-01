import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta

def match_cancellations(sales, cancellations):
    """Match cancellation lines to the earlier sale lines they reverse.

    The source data has no link between a cancellation and its original order,
    so the match is inferred:
      * Product cancellations match the same customer and stock code. Lines at
        the same unit price are used first, then the most recent ones.
      * Manual credits (stock code 'M') match only a not-yet-cancelled line of
        the same customer, on the same day, with exactly the same total value.

    Cancellations are processed in time order and only ever look backwards, so
    a match never depends on later events. Quantities that cannot be matched
    (for example, sales made before the dataset starts) are ignored.

    Returns one row per match: sale_index, known_date and quantity.
    """
    by_product = sales[['Customer ID', 'StockCode']].merge(
        cancellations[['Customer ID', 'StockCode']].drop_duplicates()
    ).drop_duplicates()
    wanted = pd.MultiIndex.from_frame(by_product)
    keys = pd.MultiIndex.from_frame(sales[['Customer ID', 'StockCode']])
    manual_customers = cancellations.loc[
        cancellations['StockCode'] == 'M', 'Customer ID'
    ].unique()
    candidates = sales[
        keys.isin(wanted) | sales['Customer ID'].isin(manual_customers)
    ].sort_values('InvoiceDate', kind='mergesort')

    product_lines, customer_lines = {}, {}
    remaining = {}
    for line in candidates[
        ['Customer ID', 'StockCode', 'Quantity', 'Price', 'InvoiceDate']
    ].itertuples(name=None):
        index, customer, code, quantity, _, _ = line
        remaining[index] = quantity
        product_lines.setdefault((customer, code), []).append(line)
        customer_lines.setdefault(customer, []).append(line)

    matches = []
    ordered = cancellations.sort_values('InvoiceDate', kind='mergesort')
    for customer, code, quantity, price, cancelled_at in ordered[
        ['Customer ID', 'StockCode', 'Quantity', 'Price', 'InvoiceDate']
    ].itertuples(index=False, name=None):
        to_cancel = -quantity
        if code == 'M':
            credit = to_cancel * price
            for index, _, _, sold, sale_price, sold_at in reversed(
                customer_lines.get(customer, [])
            ):
                if (
                    sold_at <= cancelled_at
                    and sold_at.date() == cancelled_at.date()
                    and remaining[index] == sold
                    and abs(sold * sale_price - credit) < 0.005
                ):
                    remaining[index] = 0
                    matches.append((index, cancelled_at, sold))
                    break
            continue

        earlier = [
            line for line in reversed(product_lines.get((customer, code), []))
            if line[5] <= cancelled_at and remaining[line[0]] > 0
        ]
        # Stable sort: same-price lines first, most recent first within each.
        earlier.sort(key=lambda line: abs(line[4] - price) >= 0.005)
        for line in earlier:
            matched = min(to_cancel, remaining[line[0]])
            remaining[line[0]] -= matched
            to_cancel -= matched
            matches.append((line[0], cancelled_at, matched))
            if to_cancel <= 0:
                break

    return pd.DataFrame(matches, columns=['sale_index', 'known_date', 'quantity'])


def build_orders(ledger, as_of=None):
    """Net sales against cancellations and return one row per surviving order.

    With as_of, only cancellations made on or before that calendar day are
    applied. This stops later cancellations leaking into training features.
    """
    if as_of is not None:
        cutoff = pd.to_datetime(as_of).normalize() + pd.Timedelta(days=1)
        ledger = ledger[ledger['known_date'] < cutoff]
    orders = ledger.groupby(['customer_id', 'Invoice']).agg(
        order_date=('order_date', 'min'),
        order_value=('order_value', 'sum'),
        quantity=('quantity', 'sum')
    ).reset_index()
    orders = orders[orders['quantity'] > 0].drop(columns='quantity')
    return orders.sort_values('order_date').reset_index(drop=True)


def load_real_retail_data(filename="online_retail_II.csv"):
    """Load cleaned orders with all known cancellations already netted off."""
    return build_orders(load_order_ledger(filename))


def load_order_ledger(filename="online_retail_II.csv"):
    """Load the UCI Online Retail II data as sale and cancellation entries.

    Sales are positive entries. Each matched cancellation is a negative entry
    on the original invoice, with known_date set to when it was cancelled.
    """
    # Look for the file in the current directory or a 'data' folder
    possible_paths = [
        filename,
        os.path.join("data", filename),
        os.path.join("..", filename),
        os.path.join("..", "data", filename)
    ]
    
    file_path = None
    for path in possible_paths:
        if os.path.exists(path):
            file_path = path
            break
            
    if not file_path:
        raise FileNotFoundError(
            f"Could not find {filename}. Please place the CSV file in your project root or a 'data/' folder."
        )
    
    # Read the CSV file directly
    df = pd.read_csv(file_path)

    required_columns = {
        'Invoice', 'StockCode', 'Quantity', 'InvoiceDate', 'Price', 'Customer ID'
    }
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(
            f"Dataset is missing required columns: {sorted(missing_columns)}"
        )

    # 1. Drop exact duplicate rows. The UCI Online Retail II export contains
    #    ~3% fully-duplicated line items (same invoice/stockcode/qty/price/
    #    timestamp repeated), which double-counts revenue and purchase
    #    frequency for any customer who happens to have one. Verified this
    #    against the raw file: ~34k duplicate rows, ~2.2% of total revenue,
    #    touching roughly a third of all customers.
    df = df.drop_duplicates()

    # 2. Drop rows without a customer identity or required transaction fields.
    df = df.dropna(subset=['Customer ID', 'Invoice', 'StockCode', 'InvoiceDate'])
    df['Customer ID'] = pd.to_numeric(df['Customer ID'], errors='coerce')
    df = df.dropna(subset=['Customer ID'])
    df['Customer ID'] = df['Customer ID'].astype('int64')
    df['Invoice'] = df['Invoice'].astype(str).str.strip()
    df['StockCode'] = df['StockCode'].astype(str).str.strip()
    
    # 3. Convert the fields needed to match cancellations to sales
    df['Quantity'] = pd.to_numeric(df['Quantity'], errors='coerce')
    df['Price'] = pd.to_numeric(df['Price'], errors='coerce')
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'], errors='coerce')
    df = df.dropna(subset=['InvoiceDate'])

    # 4. Separate cancellations (Invoice starting with 'C') from sales, and
    #    drop zero or negative prices (pricing errors or free items)
    df = df[df['Price'] > 0].reset_index(drop=True)
    is_cancellation = df['Invoice'].str.startswith('C')
    cancellations = df[is_cancellation & (df['Quantity'] < 0)]
    df = df[~is_cancellation & (df['Quantity'] > 0)]
    
    # 5. Filter out non-product administrative stock codes (postage, manual
    #    adjustments, bank charges, discounts, bad-debt write-offs, charity
    #    commission, samples, and literal test products). The original list
    #    here missed several of these; left in, they attach bogus line items
    #    to real customer IDs (one customer ID in this dataset is in fact a
    #    test account that only ever orders stock code TEST001/TEST002).
    non_product_codes = [
        'POST', 'DOT', 'M', 'BANK CHARGES', 'C2', 'C3', 'PADS', 'AMAZONFEE',
        'D', 'B', 'ADJUST', 'ADJUST2', 'CRUK', 'TEST001', 'TEST002', 'S', 'SP1002', 'GIFT'
    ]
    df = df[~df['StockCode'].isin(non_product_codes)]
    
    # Manual credits ('M') are kept because some reverse a real product order.
    cancellations = cancellations[
        ~cancellations['StockCode'].isin(set(non_product_codes) - {'M'})
    ]

    # 6. Use one timestamp per invoice and build the sale entries
    order_date = df.groupby(['Customer ID', 'Invoice'])['InvoiceDate'].transform('min')
    sales = pd.DataFrame({
        'customer_id': df['Customer ID'],
        'Invoice': df['Invoice'],
        'stock_code': df['StockCode'],
        'order_date': order_date,
        'known_date': order_date,
        'quantity': df['Quantity'],
        'order_value': df['Quantity'] * df['Price']
    })

    # 7. Reverse the matched part of each sale instead of ignoring cancellations
    matches = match_cancellations(df, cancellations)
    reversals = sales.loc[matches['sale_index']].reset_index(drop=True)
    unit_price = df.loc[matches['sale_index'], 'Price'].to_numpy()
    reversals['known_date'] = matches['known_date']
    reversals['quantity'] = -matches['quantity']
    reversals['order_value'] = -matches['quantity'] * unit_price
    return pd.concat([sales, reversals], ignore_index=True)

def generate_retail_transactions(num_customers=500, days=365):
    """Fallback synthetic e-commerce transactional dataset generator."""
    np.random.seed(42)
    start_date = datetime.now() - timedelta(days=days)
    records = []
    
    for customer_id in range(1001, 1001 + num_customers):
        p_buy = np.random.beta(2, 5)
        num_orders = np.random.poisson(lam=p_buy * 20) + 1
        
        for _ in range(num_orders):
            days_offset = np.random.randint(0, days)
            order_date = start_date + timedelta(days=int(days_offset))
            monetary_val = round(np.random.gamma(shape=3, scale=25), 2)
            records.append({
                "customer_id": customer_id,
                "order_date": order_date,
                "order_value": monetary_val
            })
            
    df = pd.DataFrame(records)
    return df.sort_values("order_date").reset_index(drop=True)

def aggregate_daily_orders(df):
    """Combine each customer's invoices into one purchase occasion per day."""
    required = {'customer_id', 'order_date', 'order_value'}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Transaction data is missing columns: {sorted(missing)}")

    df = df.copy()
    df['order_date'] = pd.to_datetime(df['order_date'], errors='coerce')
    df['order_value'] = pd.to_numeric(df['order_value'], errors='coerce')
    df = df.dropna(subset=['customer_id', 'order_date', 'order_value'])
    df = df[np.isfinite(df['order_value']) & (df['order_value'] >= 0)]
    df['order_date'] = df['order_date'].dt.normalize()
    return (
        df.groupby(['customer_id', 'order_date'], as_index=False, sort=True)
        .agg(order_value=('order_value', 'sum'))
        .sort_values(['customer_id', 'order_date'], kind='mergesort')
        .reset_index(drop=True)
    )


def transform_to_rfm(df, observation_date=None):
    """Convert transactions to daily-basket RFM features for BG/NBD models."""
    daily = aggregate_daily_orders(df)
    if daily.empty:
        raise ValueError("Transaction data is empty after validation")

    if observation_date is None:
        observation_date = daily['order_date'].max()
    else:
        observation_date = pd.to_datetime(observation_date).normalize()

    if pd.isna(observation_date):
        raise ValueError("observation_date is not valid")
    daily = daily[daily['order_date'] <= observation_date].copy()
    if daily.empty:
        raise ValueError("No transactions occur on or before observation_date")

    customer_summary = daily.groupby('customer_id').agg(
        purchase_days=('order_date', 'size'),
        first_purchase=('order_date', 'min'),
        last_purchase=('order_date', 'max')
    )
    customer_summary['frequency'] = customer_summary['purchase_days'] - 1
    customer_summary['recency'] = (
        customer_summary['last_purchase'] - customer_summary['first_purchase']
    ).dt.days
    observation_end = observation_date + pd.Timedelta(days=1)
    customer_summary['T'] = (
        observation_end - customer_summary['first_purchase']
    ).dt.days

    daily['purchase_number'] = daily.groupby('customer_id').cumcount()
    repeat_value = (
        daily.loc[daily['purchase_number'] > 0]
        .groupby('customer_id')['order_value']
        .mean()
    )
    customer_summary['monetary_value'] = (
        repeat_value.reindex(customer_summary.index).fillna(0)
    )

    rfm = customer_summary[
        ['frequency', 'recency', 'T', 'monetary_value']
    ].reset_index()
    if ((rfm['frequency'] == 0) != (rfm['recency'] == 0)).any():
        raise RuntimeError("Daily RFM invariant frequency == 0 iff recency == 0 was violated")
    if (rfm['T'] <= 0).any() or (rfm['recency'] > rfm['T']).any():
        raise RuntimeError("Daily RFM time invariants were violated")
    return rfm

if __name__ == "__main__":
    df_raw = load_real_retail_data()
    rfm_df = transform_to_rfm(df_raw)
    print("Real RFM Sample Loaded Successfully:")
    print(rfm_df.head())