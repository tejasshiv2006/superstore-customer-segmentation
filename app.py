import pandas as pd
from dash import Dash, dcc, html, Input, Output
import plotly.express as px

# Load Dataset
df = pd.read_csv(r"C:\Users\Tejas\Desktop\Tejas\Data Science Intern Tasks\Sample - Superstore.csv", encoding="latin1")

# Convert Date Column
df['Order Date'] = pd.to_datetime(df['Order Date'])

# Create App
app = Dash(__name__)

# Layout
app.layout = html.Div([
    html.H1(
        "Sales & Revenue Analysis Dashboard",
        style={'textAlign': 'center'}
    ),

    html.Label("Select Region:"),
    dcc.Dropdown(
        id='region_filter',
        options=[{'label': r, 'value': r}
                 for r in sorted(df['Region'].unique())],
        value=None,
        multi=True,
        placeholder="Select Region"
    ),

    html.Br(),

    html.Div([
        html.Div(id='sales_kpi',
                 style={'width': '30%',
                        'display': 'inline-block',
                        'textAlign': 'center'}),

        html.Div(id='profit_kpi',
                 style={'width': '30%',
                        'display': 'inline-block',
                        'textAlign': 'center'}),

        html.Div(id='orders_kpi',
                 style={'width': '30%',
                        'display': 'inline-block',
                        'textAlign': 'center'})
    ]),

    html.Br(),

    dcc.Graph(id='revenue_trend'),

    html.Br(),

    dcc.Graph(id='category_sales'),

    html.Br(),

    dcc.Graph(id='top_products')
])

# Callback
@app.callback(
    [
        Output('sales_kpi', 'children'),
        Output('profit_kpi', 'children'),
        Output('orders_kpi', 'children'),
        Output('revenue_trend', 'figure'),
        Output('category_sales', 'figure'),
        Output('top_products', 'figure')
    ],
    Input('region_filter', 'value')
)
def update_dashboard(selected_regions):

    filtered_df = df.copy()

    if selected_regions:
        filtered_df = filtered_df[
            filtered_df['Region'].isin(selected_regions)
        ]

    total_sales = filtered_df['Sales'].sum()
    total_profit = filtered_df['Profit'].sum()
    total_orders = filtered_df['Order ID'].nunique()

    # KPI Cards
    sales_card = html.Div([
        html.H3("Total Sales"),
        html.H2(f"${total_sales:,.0f}")
    ])

    profit_card = html.Div([
        html.H3("Total Profit"),
        html.H2(f"${total_profit:,.0f}")
    ])

    orders_card = html.Div([
        html.H3("Total Orders"),
        html.H2(f"{total_orders}")
    ])

    # Revenue Trend
    monthly_sales = (
    filtered_df
    .resample('ME', on='Order Date')['Sales']
    .sum()
    .reset_index()
)

    revenue_fig = px.line(
        monthly_sales,
        x='Order Date',
        y='Sales',
        title='Revenue Trend'
    )

    # Category Sales
    category_sales = (
        filtered_df
        .groupby('Category')['Sales']
        .sum()
        .reset_index()
    )

    category_fig = px.bar(
        category_sales,
        x='Category',
        y='Sales',
        title='Sales by Category'
    )

    # Top Products
    top_products = (
        filtered_df
        .groupby('Product Name')['Sales']
        .sum()
        .sort_values(ascending=False)
        .head(10)
        .reset_index()
    )

    product_fig = px.bar(
        top_products,
        x='Sales',
        y='Product Name',
        orientation='h',
        title='Top 10 Products by Sales'
    )

    return (
        sales_card,
        profit_card,
        orders_card,
        revenue_fig,
        category_fig,
        product_fig
    )

# Run App
if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=8050)