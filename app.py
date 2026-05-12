# ================= IMPORTS =================
from flask import Flask, render_template_string, request
import pandas as pd
import json
import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import base64
import os
import numpy as np

from io import BytesIO

from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    auc,
    accuracy_score,
    silhouette_score,
    silhouette_samples
)

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering

import scipy.cluster.hierarchy as sch
from mpl_toolkits.mplot3d import Axes3D

# ================= APP =================
app = Flask(__name__)

# ================= LOAD DATA =================
df = pd.read_csv("weather.csv")
df = df.dropna()

# ================= BASE HTML =================
BASE_HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>Weather Dashboard</title>

    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>

    <style>

        body {
            margin: 0;
            font-family: Arial;
            background: url('https://images.unsplash.com/photo-1501630834273-4b5604d2ee31') no-repeat center center fixed;
            background-size: cover;
            color: white;
        }

        body::before {
            content: "";
            position: fixed;
            top:0;
            left:0;
            width:100%;
            height:100%;
            background: rgba(0,0,0,0.5);
            z-index:-1;
        }

        .navbar{
            display:flex;
            justify-content:space-between;
            padding:15px 40px;
            background: rgba(0,0,0,0.4);
            backdrop-filter: blur(10px);
        }

        .navbar a{
            color:white;
            text-decoration:none;
            margin:0 10px;
            font-weight:bold;
        }

        .container{
            display:flex;
            justify-content:center;
            align-items:center;
            min-height:85vh;
            padding:20px;
        }

        .card{
            background: rgba(255,255,255,0.15);
            backdrop-filter: blur(15px);
            color:white;
            padding:40px;
            border-radius:20px;
            width:500px;
            text-align:center;
            box-shadow:0 8px 30px rgba(0,0,0,0.4);
        }

        h1{
            color:#00e5ff;
        }

        .btn{
            margin-top:20px;
            padding:10px 25px;
            background:#00b4d8;
            color:white;
            border:none;
            border-radius:10px;
            cursor:pointer;
        }

        .btn:hover{
            background:#0077b6;
        }

        .content-box{
            width:90%;
            margin:auto;
            background: rgba(255,255,255,0.15);
            backdrop-filter: blur(15px);
            color:white;
            padding:30px;
            border-radius:20px;
            box-shadow:0 8px 30px rgba(0,0,0,0.4);
        }

        canvas{
            margin-top:25px;
            background:white;
            padding:10px;
            border-radius:12px;
            width:500px !important;
            height:350px !important;
            display:block;
            margin-left:auto;
            margin-right:auto;
        }

        .kpi-container{
            display:flex;
            justify-content:space-between;
            gap:15px;
            margin-top:25px;
            flex-wrap:wrap;
        }

        .kpi-card{
            flex:1;
            min-width:150px;
            background:linear-gradient(135deg,#00b4d8,#0077b6);
            padding:20px;
            border-radius:15px;
            text-align:center;
        }

        .kpi-value{
            font-size:26px;
            font-weight:bold;
        }

        .kpi-label{
            margin-top:5px;
        }

        input,select{
            width:100%;
            padding:10px;
            border:none;
            border-radius:8px;
        }

    </style>
</head>

<body>

    <div class="navbar">

        <div>
            <b>🌦️ WeatherInsight</b>
        </div>

        <div>
            <a href="/">Home</a>
            <a href="/explore">Explore</a>
            <a href="/dashboard">Dashboard</a>
            <a href="/prediction">Prediction</a>
            <a href="/analysis">Analysis</a>
        </div>

    </div>

    <div class="container">
        {{content|safe}}
    </div>

</body>
</html>
"""

# ================= HOME =================
@app.route('/')
def home():

    content = """
    <div class="card">

        <h1>Weather Data Analysis</h1>

        <p>
            Explore temperature, rainfall,
            wind patterns and predictions.
        </p>

        <p>📊 16,540 Instances</p>
        <p>📁 14 Attributes</p>

        <a href="/explore">
            <button class="btn">Explore →</button>
        </a>

    </div>
    """

    return render_template_string(BASE_HTML, content=content)

# ================= EXPLORE =================
@app.route('/explore')
def explore():

    filter_type = request.args.get('filter')

    content = """
    <div class="content-box">

        <h2>Select Data Range</h2>

        <a href="/explore?filter=week">
            <button class="btn">This Week</button>
        </a>

        <a href="/explore?filter=month">
            <button class="btn">This Month</button>
        </a>

        <a href="/explore?filter=year">
            <button class="btn">This Year</button>
        </a>

        <a href="/explore?filter=all">
            <button class="btn">All Data</button>
        </a>
    """

    if filter_type:

        temp_df = df.copy()

        if filter_type == 'week':
            temp_df = temp_df.tail(200)

        elif filter_type == 'month':
            temp_df = temp_df.tail(500)

        elif filter_type == 'year':
            temp_df = temp_df.tail(2000)

        state_temp = (
            temp_df.groupby("Station.State")["Data.Temperature.Avg Temp"]
            .mean()
            .sort_values(ascending=False)
            .head(6)
        )

        wind = (
            temp_df.groupby("Station.State")["Data.Wind.Speed"]
            .mean()
            .sort_values(ascending=False)
            .head(6)
        )

        month_temp = temp_df.groupby("Date.Month")["Data.Temperature.Avg Temp"].mean()

        rain = temp_df.groupby("Date.Month")["Data.Precipitation"].sum()

        def convert(series):
            labels = json.dumps([str(x) for x in series.index])
            data = json.dumps([float(x) for x in series.values])
            return labels, data

        l1,d1 = convert(state_temp)
        l2,d2 = convert(month_temp)
        l3,d3 = convert(rain)
        l4,d4 = convert(wind)

        scatter_data = [
            {
                "x": float(x),
                "y": float(y)
            }
            for x,y in zip(
                temp_df["Data.Temperature.Avg Temp"].head(50),
                temp_df["Data.Precipitation"].head(50)
            )
        ]

        scatter_json = json.dumps(scatter_data)

        content += f"""

        <h3>🌡️ Top Hottest States</h3>
        <canvas id="c1"></canvas>

        <h3>📈 Monthly Temperature</h3>
        <canvas id="c2"></canvas>

        <h3>🌧️ Rainfall Trend</h3>
        <canvas id="c3"></canvas>

        <h3>🌦️ Temperature vs Rainfall</h3>
        <canvas id="c4"></canvas>

        <h3>💨 Wind Speed</h3>
        <canvas id="c5"></canvas>

        <script>

        // CHART 1
        new Chart(c1,{{
            type:'bar',

            data:{{
                labels:{l1},
                datasets:[{{
                    label:'Temperature',
                    data:{d1}
                }}]
            }},

            options:{{
                indexAxis:'y',

                scales:{{
                    x:{{
                        title:{{
                            display:true,
                            text:'Temperature'
                        }}
                    }},
                    y:{{
                        title:{{
                            display:true,
                            text:'States'
                        }}
                    }}
                }}
            }}
        }});

        // CHART 2
        new Chart(c2,{{
            type:'line',

            data:{{
                labels:{l2},
                datasets:[{{
                    label:'Temperature',
                    data:{d2}
                }}]
            }},

            options:{{
                scales:{{
                    x:{{
                        title:{{
                            display:true,
                            text:'Month'
                        }}
                    }},
                    y:{{
                        title:{{
                            display:true,
                            text:'Temperature'
                        }}
                    }}
                }}
            }}
        }});

        // CHART 3
        new Chart(c3,{{
            type:'line',

            data:{{
                labels:{l2},
                datasets:[{{
                    label:'Rainfall',
                    data:{d3}
                }}]
            }},

            options:{{
                scales:{{
                    x:{{
                        title:{{
                            display:true,
                            text:'Month'
                        }}
                    }},
                    y:{{
                        title:{{
                            display:true,
                            text:'Rainfall'
                        }}
                    }}
                }}
            }}
        }});

        // CHART 4
        new Chart(c4,{{
            type:'scatter',

            data:{{
                datasets:[{{
                    label:'Temp vs Rain',
                    data:{scatter_json}
                }}]
            }},

            options:{{
                scales:{{
                    x:{{
                        title:{{
                            display:true,
                            text:'Temperature'
                        }}
                    }},
                    y:{{
                        title:{{
                            display:true,
                            text:'Rainfall'
                        }}
                    }}
                }}
            }}
        }});

        // CHART 5
        new Chart(c5,{{
            type:'doughnut',

            data:{{
                labels:{l4},
                datasets:[{{
                    data:{d4}
                }}]
            }},

            options:{{
                plugins:{{
                    title:{{
                        display:true,
                        text:'Wind Speed States'
                    }}
                }}
            }}
        }});

        </script>
        """

    content += "</div>"

    return render_template_string(BASE_HTML, content=content)

# ================= DASHBOARD =================
@app.route('/dashboard')
def dashboard():

    temp_df = df.copy()

    avg_temp = round(temp_df["Data.Temperature.Avg Temp"].mean(),2)
    total_rain = round(temp_df["Data.Precipitation"].sum(),2)
    avg_wind = round(temp_df["Data.Wind.Speed"].mean(),2)
    total_cities = temp_df["Station.City"].nunique()

    month_temp = temp_df.groupby("Date.Month")["Data.Temperature.Avg Temp"].mean()

    rain = temp_df.groupby("Date.Month")["Data.Precipitation"].sum()

    top_hot = (
        temp_df.groupby("Station.City")["Data.Temperature.Max Temp"]
        .max()
        .sort_values(ascending=False)
        .head(5)
    )

    top_cold = (
        temp_df.groupby("Station.State")["Data.Temperature.Min Temp"]
        .min()
        .sort_values()
        .head(5)
    )

    scatter_df = temp_df[
        ["Data.Temperature.Avg Temp","Data.Wind.Speed"]
    ].dropna().head(200)

    def convert(series):
        return (
            json.dumps(list(map(str, series.index))),
            json.dumps(list(map(float, series.values)))
        )

    l1,d1 = convert(month_temp)
    l2,d2 = convert(rain)
    l3,d3 = convert(top_hot)
    l4,d4 = convert(top_cold)

    scatter_x = json.dumps(
        list(map(float, scatter_df["Data.Temperature.Avg Temp"]))
    )

    scatter_y = json.dumps(
        list(map(float, scatter_df["Data.Wind.Speed"]))
    )

    content = f"""
    <div class="content-box">

        <h2>Dashboard Overview</h2>

        <div class="kpi-container">

            <div class="kpi-card">
                <div class="kpi-value">🌡️ {avg_temp}</div>
                <div class="kpi-label">Avg Temp</div>
            </div>

            <div class="kpi-card">
                <div class="kpi-value">🌧️ {total_rain}</div>
                <div class="kpi-label">Rainfall</div>
            </div>

            <div class="kpi-card">
                <div class="kpi-value">💨 {avg_wind}</div>
                <div class="kpi-label">Wind</div>
            </div>

            <div class="kpi-card">
                <div class="kpi-value">📍 {total_cities}</div>
                <div class="kpi-label">Cities</div>
            </div>

        </div>

        <h3>Monthly Temperature</h3>
        <canvas id="c1"></canvas>

        <h3>Rainfall Distribution</h3>
        <canvas id="c2"></canvas>

        <h3>Top Hot Cities</h3>
        <canvas id="c3"></canvas>

        <h3>Top Cold States</h3>
        <canvas id="c4"></canvas>

        <h3>Temperature vs Wind</h3>
        <canvas id="c5"></canvas>

        <script>

        // CHART 1
        new Chart(c1,{{
            type:'line',

            data:{{
                labels:{l1},
                datasets:[{{
                    label:'Temperature',
                    data:{d1}
                }}]
            }},

            options:{{
                scales:{{
                    x:{{
                        title:{{
                            display:true,
                            text:'Month'
                        }}
                    }},
                    y:{{
                        title:{{
                            display:true,
                            text:'Temperature'
                        }}
                    }}
                }}
            }}
        }});

        // CHART 2
        new Chart(c2,{{
            type:'bar',

            data:{{
                labels:{l2},
                datasets:[{{
                    label:'Rainfall',
                    data:{d2}
                }}]
            }},

            options:{{
                scales:{{
                    x:{{
                        title:{{
                            display:true,
                            text:'Month'
                        }}
                    }},
                    y:{{
                        title:{{
                            display:true,
                            text:'Rainfall'
                        }}
                    }}
                }}
            }}
        }});

        // CHART 3
        new Chart(c3,{{
            type:'bar',

            data:{{
                labels:{l3},
                datasets:[{{
                    label:'Temperature',
                    data:{d3}
                }}]
            }},

            options:{{
                scales:{{
                    x:{{
                        title:{{
                            display:true,
                            text:'City'
                        }}
                    }},
                    y:{{
                        title:{{
                            display:true,
                            text:'Temperature'
                        }}
                    }}
                }}
            }}
        }});

        // CHART 4
        new Chart(c4,{{
            type:'bar',

            data:{{
                labels:{l4},
                datasets:[{{
                    label:'Temperature',
                    data:{d4}
                }}]
            }},

            options:{{
                scales:{{
                    x:{{
                        title:{{
                            display:true,
                            text:'State'
                        }}
                    }},
                    y:{{
                        title:{{
                            display:true,
                            text:'Temperature'
                        }}
                    }}
                }}
            }}
        }});

        // CHART 5
        new Chart(c5,{{
            type:'scatter',

            data:{{
                datasets:[{{
                    label:'Temp vs Wind',

                    data:{scatter_x}.map((x,i)=>{{
                        return {{
                            x:x,
                            y:{scatter_y}[i]
                        }}
                    }})
                }}]
            }},

            options:{{
                scales:{{
                    x:{{
                        title:{{
                            display:true,
                            text:'Temperature'
                        }}
                    }},
                    y:{{
                        title:{{
                            display:true,
                            text:'Wind Speed'
                        }}
                    }}
                }}
            }}
        }});

        </script>

    </div>
    """

    return render_template_string(BASE_HTML, content=content)

# ================= ANALYSIS =================
@app.route('/analysis')
def analysis():

    temp_df = df.copy()
    selected_state = request.args.get('state', 'All')

    # ================= FILTER =================
    if selected_state != 'All':
        temp_df = temp_df[
            temp_df["Station.State"] == selected_state
        ]

    # ================= INSIGHTS =================
    hottest_city = temp_df.groupby(
        "Station.City"
    )["Data.Temperature.Max Temp"].max().idxmax()

    hottest_value = round(
        temp_df["Data.Temperature.Max Temp"].max(), 2
    )

    rain_month = temp_df.groupby(
        "Date.Month"
    )["Data.Precipitation"].sum().idxmax()

    # ================= DATA =================
    month_temp = temp_df.groupby(
        "Date.Month"
    )["Data.Temperature.Avg Temp"].mean()

    rain = temp_df.groupby(
        "Date.Month"
    )["Data.Precipitation"].sum()

    top_city = (
        temp_df.groupby("Station.City")
        ["Data.Temperature.Avg Temp"]
        .mean()
        .sort_values(ascending=False)
        .head(5)
    )

    temp_range = temp_df.groupby("Date.Month").apply(
        lambda x:
        x["Data.Temperature.Max Temp"].mean() -
        x["Data.Temperature.Min Temp"].mean()
    )

    scatter_data = json.dumps([
        {
            "x": float(x),
            "y": float(y)
        }
        for x, y in zip(
            temp_df["Data.Temperature.Avg Temp"].head(100),
            temp_df["Data.Precipitation"].head(100)
        )
    ])

    dry_days = len(
        temp_df[temp_df["Data.Precipitation"] == 0]
    )

    rainy_days = len(
        temp_df[temp_df["Data.Precipitation"] > 0]
    )

    extreme = temp_df[
        (temp_df["Data.Temperature.Max Temp"] > 40) |
        (temp_df["Data.Temperature.Min Temp"] < 10)
    ]

    extreme_count = len(extreme)

    def convert(series):

        return (
            json.dumps([str(x) for x in series.index]),
            json.dumps([float(x) for x in series.values])
        )

    l2, d2 = convert(month_temp)
    l3, d3 = convert(rain)
    l5, d5 = convert(top_city)
    l6, d6 = convert(temp_range)

    pie_labels = json.dumps([
        "Dry Days",
        "Rainy Days"
    ])

    pie_data = json.dumps([
        dry_days,
        rainy_days
    ])

    # ================= CLUSTERING =================

    features = temp_df[[
        "Data.Temperature.Avg Temp",
        "Data.Precipitation",
        "Data.Wind.Speed"
    ]].dropna().sample(
        min(500, len(temp_df))
    )

    scaler = StandardScaler()
    X = scaler.fit_transform(features)

    model = AgglomerativeClustering(
        n_clusters=3
    )

    labels_cluster = model.fit_predict(X)

    sil_score = round(
        silhouette_score(X, labels_cluster),
        3
    )

    if not os.path.exists("static"):
        os.makedirs("static")

    # ================= SCATTER =================
    plt.figure(figsize=(6,4))

    plt.scatter(
        X[:,0],
        X[:,1],
        c=labels_cluster
    )

    plt.title("Cluster Scatter")
    plt.xlabel("Temperature")
    plt.ylabel("Precipitation")

    plt.savefig("static/scatter.png")
    plt.close()

    # ================= 3D =================
    fig = plt.figure(figsize=(6,4))

    ax = fig.add_subplot(
        111,
        projection='3d'
    )

    ax.scatter(
        X[:,0],
        X[:,1],
        X[:,2],
        c=labels_cluster
    )

    ax.set_xlabel("Temp")
    ax.set_ylabel("Rain")
    ax.set_zlabel("Wind")

    plt.savefig("static/3d.png")
    plt.close()

    # ================= DENDROGRAM =================
    plt.figure(figsize=(7,4))

    sch.dendrogram(
        sch.linkage(X[:50], method='ward'),
        truncate_mode='level',
        p=3
    )

    plt.title("Dendrogram")

    plt.savefig("static/dendrogram.png")
    plt.close()

    # ================= SILHOUETTE =================
    sample_vals = silhouette_samples(
        X,
        labels_cluster
    )

    plt.figure(figsize=(6,4))

    y_lower = 10

    for i in range(3):

        vals = sample_vals[
            labels_cluster == i
        ]

        vals.sort()

        size = len(vals)

        y_upper = y_lower + size

        plt.fill_betweenx(
            np.arange(y_lower, y_upper),
            0,
            vals
        )

        y_lower = y_upper + 10

    plt.title("Silhouette Plot")

    plt.xlabel("Score")
    plt.ylabel("Cluster")

    plt.savefig("static/silhouette.png")
    plt.close()

    # ================= MODEL EVALUATION =================
    temp_df["RainBinary"] = temp_df[
        "Data.Precipitation"
    ].apply(
        lambda x: 1 if x > 0 else 0
    )

    y_true = temp_df["RainBinary"].head(500)

    y_pred = (
        temp_df[
            "Data.Temperature.Avg Temp"
        ].head(500) < 25
    ).astype(int)

    acc = round(
        accuracy_score(y_true, y_pred) * 100,
        2
    )

    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(4,4))

    plt.imshow(cm)

    plt.title("Confusion Matrix")

    buf = BytesIO()

    plt.savefig(buf, format='png')

    buf.seek(0)

    cm_img = base64.b64encode(
        buf.getvalue()
    ).decode()

    plt.close()

    fpr, tpr, _ = roc_curve(
        y_true,
        y_pred
    )

    roc_auc = round(
        auc(fpr, tpr),
        2
    )

    plt.figure(figsize=(4,4))

    plt.plot(fpr, tpr)

    plt.title("ROC Curve")

    buf2 = BytesIO()

    plt.savefig(buf2, format='png')

    buf2.seek(0)

    roc_img = base64.b64encode(
        buf2.getvalue()
    ).decode()

    plt.close()

    # ================= STATE DROPDOWN =================
    states = sorted(
        df["Station.State"].dropna().unique()
    )

    state_options = "".join([

        f"""
        <option value="{s}"
        {'selected' if s == selected_state else ''}>
        {s}
        </option>
        """

        for s in states
    ])

    # ================= HTML =================
    content = f"""

    <div class="content-box">

        <h2 style="
            text-align:center;
            margin-bottom:30px;
            color:#00e5ff;
        ">
            📊 Analysis & Insights
        </h2>

        <!-- FILTER -->
        <div style="
            display:flex;
            justify-content:center;
            margin-bottom:30px;
        ">

            <form method="get" style="
                display:flex;
                gap:15px;
                align-items:center;
                flex-wrap:wrap;
            ">

                <select
                    name="state"
                    style="
                        padding:12px;
                        border-radius:10px;
                        border:none;
                        width:250px;
                    "
                >

                    <option value="All">
                        Select State
                    </option>

                    {state_options}

                </select>

                <button class="btn">
                    Apply Filter
                </button>

            </form>

        </div>

        <!-- INSIGHTS -->
        <div style="
            display:grid;
            grid-template-columns:repeat(auto-fit,minmax(220px,1fr));
            gap:20px;
            margin-bottom:40px;
        ">

            <div class="kpi-card">
                <div class="kpi-value">
                    🔥 {round(hottest_value,1)}°C
                </div>
                <div class="kpi-label">
                    Hottest City:
                    {hottest_city}
                </div>
            </div>

            <div class="kpi-card">
                <div class="kpi-value">
                    🌧️ Month {rain_month}
                </div>
                <div class="kpi-label">
                    Highest Rainfall
                </div>
            </div>

            <div class="kpi-card">
                <div class="kpi-value">
                    ⚠️ {extreme_count}
                </div>
                <div class="kpi-label">
                    Extreme Weather Days
                </div>
            </div>

            <div class="kpi-card">
                <div class="kpi-value">
                    📈 {sil_score}
                </div>
                <div class="kpi-label">
                    Silhouette Score
                </div>
            </div>

        </div>

        <!-- CHARTS -->
        <div style="
            display:grid;
            grid-template-columns:1fr 1fr;
            gap:30px;
        ">

            <div>
                <h3>🌡️ Monthly Temperature</h3>
                <canvas id="c2"></canvas>
            </div>

            <div>
                <h3>🌧️ Rainfall Trend</h3>
                <canvas id="c3"></canvas>
            </div>

            <div>
                <h3>🏙️ Top Cities Temperature</h3>
                <canvas id="c5"></canvas>
            </div>

            <div>
                <h3>📉 Temperature Range</h3>
                <canvas id="c7"></canvas>
            </div>

            <div>
                <h3>🌦️ Dry vs Rainy Days</h3>
                <canvas id="c8"></canvas>
            </div>

            <div>
                <h3>🌡️ Temp vs Rainfall</h3>
                <canvas id="c6"></canvas>
            </div>

        </div>

        <!-- CLUSTERING -->
        <h2 style="
            margin-top:50px;
            text-align:center;
            color:#00e5ff;
        ">
            🤖 Clustering Analysis
        </h2>

        <div style="
            display:grid;
            grid-template-columns:1fr 1fr;
            gap:25px;
            margin-top:25px;
        ">

            <div>
                <img src="/static/scatter.png"
                style="
                    width:100%;
                    border-radius:15px;
                ">
            </div>

            <div>
                <img src="/static/3d.png"
                style="
                    width:100%;
                    border-radius:15px;
                ">
            </div>

            <div>
                <img src="/static/dendrogram.png"
                style="
                    width:100%;
                    border-radius:15px;
                ">
            </div>

            <div>
                <img src="/static/silhouette.png"
                style="
                    width:100%;
                    border-radius:15px;
                ">
            </div>

        </div>

        <!-- MODEL -->
        <h2 style="
            margin-top:50px;
            text-align:center;
            color:#00e5ff;
        ">
            🎯 Model Evaluation
        </h2>

        <div style="
            display:flex;
            gap:30px;
            flex-wrap:wrap;
            justify-content:center;
            margin-top:20px;
        ">

            <div class="kpi-card"
            style="max-width:250px;">

                <div class="kpi-value">
                    {acc}%
                </div>

                <div class="kpi-label">
                    Accuracy
                </div>

            </div>

            <div class="kpi-card"
            style="max-width:250px;">

                <div class="kpi-value">
                    {roc_auc}
                </div>

                <div class="kpi-label">
                    ROC AUC
                </div>

            </div>

        </div>

        <div style="
            display:flex;
            gap:30px;
            flex-wrap:wrap;
            justify-content:center;
            margin-top:30px;
        ">

            <img src="data:image/png;base64,{cm_img}"
            style="
                width:400px;
                border-radius:15px;
            ">

            <img src="data:image/png;base64,{roc_img}"
            style="
                width:400px;
                border-radius:15px;
            ">

        </div>

        
        // MONTH TEMP
        <script>

        // MONTH TEMP
        new Chart(c2,{{
            type:'line',

            data:{{
                labels:{l2},

                datasets:[{{
                    label:'Temperature',
                    data:{d2},
                    fill:true,
                    tension:0.4
                }}]
            }},

            options:{{
                scales:{{
                    x:{{
                        title:{{
                            display:true,
                            text:'Month'
                        }}
                    }},

                    y:{{
                        title:{{
                            display:true,
                            text:'Temperature'
                        }}
                    }}
                }}
            }}
        }});

        // RAIN
        new Chart(c3,{{
            type:'bar',

            data:{{
                labels:{l3},

                datasets:[{{
                    label:'Rainfall',
                    data:{d3}
                }}]
            }},

            options:{{
                scales:{{
                    x:{{
                        title:{{
                            display:true,
                            text:'Month'
                        }}
                    }},

                    y:{{
                        title:{{
                            display:true,
                            text:'Rainfall'
                        }}
                    }}
                }}
            }}
        }});

        // TOP CITY
        new Chart(c5,{{
            type:'doughnut',

            data:{{
                labels:{l5},

                datasets:[{{
                    data:{d5}
                }}]
            }},

            options:{{
                plugins:{{
                    title:{{
                        display:true,
                        text:'Top Cities Temperature'
                    }}
                }}
            }}
        }});

        // TEMP RANGE
        new Chart(c7,{{
            type:'radar',

            data:{{
                labels:{l6},

                datasets:[{{
                    label:'Range',
                    data:{d6}
                }}]
            }}
        }});

        // PIE
        new Chart(c8,{{
            type:'pie',

            data:{{
                labels:{pie_labels},

                datasets:[{{
                    data:{pie_data}
                }}]
            }}
        }});

        // SCATTER
        new Chart(c6,{{
            type:'scatter',

            data:{{
                datasets:[{{
                    label:'Temp vs Rain',
                    data:{scatter_data}
                }}]
            }},

            options:{{
                scales:{{
                    x:{{
                        title:{{
                            display:true,
                            text:'Temperature'
                        }}
                    }},

                    y:{{
                        title:{{
                            display:true,
                            text:'Rainfall'
                        }}
                    }}
                }}
            }}
        }});

        </script>

    </div>
    """

    return render_template_string(
        BASE_HTML,
        content=content
    )

@app.route('/prediction')
def prediction():

    content = """
    
    <div style="
        display:flex;
        gap:30px;
        align-items:flex-start;
        justify-content:center;
        flex-wrap:wrap;
    ">

    <form method="POST" action="/predict_result" style="
        display:flex;
        gap:30px;
        width:100%;
        justify-content:center;
        align-items:flex-start;
        flex-wrap:wrap;
    ">
    <!-- LEFT SIDE -->

    <div class="content-box" style="
        flex:1;
        max-width:320px;
        min-height:420px;
        margin-top:0;
    ">
        <h2>🌦️ Input Attributes</h2>

        <label>Temperature</label><br>
        <input type="number" name="temperature" id="temp"><br><br>

        <label>Wind Speed</label><br>
        <input type="number" name="wind_speed" id="wind"><br><br>

        <label>Wind Direction</label><br>
        <input type="number" name="wind_dir"><br><br>

        <label>Precipitation</label><br>
        <input type="number" step="0.1" name="precipitation" id="precip"><br><br>

        <label>Month</label><br>
        <input type="number" name="month" min="1" max="12"><br><br>

        
        <!-- STATE DROPDOWN -->
        <label>State</label><br>
        <select name="state" id="state" onchange="updateCities()">
            <option value="">Select State</option>
            <option value="Alabama">Alabama</option>
            <option value="Alaska">Alaska</option>
            <option value="Arizona">Arizona</option>
            <option value="Arkansas">Arkansas</option>
            <option value="California">California</option>
            <option value="Colorado">Colorado</option>
            <option value="Connecticut">Connecticut</option>
            <option value="Delaware">Delaware</option>
            <option value="Florida">Florida</option>
            <option value="Georgia">Georgia</option>
            <option value="Hawaii">Hawaii</option>
            <option value="Idaho">Idaho</option>
            <option value="Illinois">Illinois</option>
            <option value="Indiana">Indiana</option>
            <option value="Iowa">Iowa</option>
            <option value="Kansas">Kansas</option>
            <option value="Kentucky">Kentucky</option>
            <option value="Louisiana">Louisiana</option>
            <option value="Maine">Maine</option>
            <option value="Maryland">Maryland</option>
            <option value="Massachusetts">Massachusetts</option>
            <option value="Michigan">Michigan</option>
            <option value="Minnesota">Minnesota</option>
            <option value="Mississippi">Mississippi</option>
            <option value="Missouri">Missouri</option>
            <option value="Montana">Montana</option>
            <option value="Nebraska">Nebraska</option>
            <option value="Nevada">Nevada</option>
            <option value="New Hampshire">New Hampshire</option>
            <option value="New Jersey">New Jersey</option>
            <option value="New Mexico">New Mexico</option>
            <option value="New York">New York</option>
            <option value="North Carolina">North Carolina</option>
            <option value="North Dakota">North Dakota</option>
            <option value="Ohio">Ohio</option>
            <option value="Oklahoma">Oklahoma</option>
            <option value="Oregon">Oregon</option>
            <option value="Pennsylvania">Pennsylvania</option>
            <option value="Puerto Rico">Puerto Rico</option>
            <option value="Rhode Island">Rhode Island</option>
            <option value="South Carolina">South Carolina</option>
            <option value="South Dakota">South Dakota</option>
            <option value="Tennessee">Tennessee</option>
            <option value="Texas">Texas</option>
            <option value="Utah">Utah</option>
            <option value="Vermont">Vermont</option>
            <option value="Virginia">Virginia</option>
            <option value="Washington">Washington</option>
            <option value="West Virginia">West Virginia</option>
            <option value="Wisconsin">Wisconsin</option>
            <option value="Wyoming">Wyoming</option>
        </select><br><br>
        <!-- CITY DROPDOWN -->
        <label>City</label><br>
        <select name="city" id="city">
            <option value="">Select City</option>
        </select><br><br>

        <!-- RAIN INPUT -->
        
        <label>Rain</label><br>
        <select name="rain" id="rain">
            <option value="yes">Yes</option>
            <option value="no">No</option>
        </select><br><br>
        <!-- BUTTON -->
        <button class="btn" type="submit" style="background:blue;color:white;">
            Predict
        </button>

    </div>

    <!-- RIGHT SIDE -->
    <div class="content-box" style="flex:1;">

        <h2>🎯 To Predict</h2>

        <input type="radio" name="target" value="rain" onclick="disableInputs('rain')"> 🌧️ Rain<br><br>
        <input type="radio" name="target" value="temperature" onclick="disableInputs('temp')"> 🌡️ Temperature<br><br>
        <input type="radio" name="target" value="wind_speed" onclick="disableInputs('wind')"> 💨 Wind Speed<br><br>
        <input type="radio" name="target" value="precipitation" onclick="disableInputs('precip')"> 🌧️ Precipitation<br><br>

        <p>👉 Select one prediction target</p>

    </div>

    </form>

    </div>

    <script>
    function disableInputs(type){

        document.getElementById("temp").disabled = false;
        document.getElementById("wind").disabled = false;
        document.getElementById("precip").disabled = false;

        if(type == "rain"){
            
            document.getElementById("rain").disabled = true;
        }

        if(type == "temp"){
            document.getElementById("temp").disabled = true;
        }

        if(type == "wind"){
            document.getElementById("wind").disabled = true;
        }

        if(type == "precip"){
            document.getElementById("precip").disabled = true;
        }
    }

    // CITY FILTER BASED ON STATE

    function updateCities(){

        let state = document.getElementById("state").value;
        let city = document.getElementById("city");

        city.innerHTML = "";

        let data = {
            "Alabama": ["Birmingham","Huntsville","Mobile","Montgomery"],
            "Alaska": [
                "Anchorage","Annette","Bethel","Bettles","Cold Bay","Cordova",
                "Delta Junction/Ft Greely","Fairbanks","Gulkana","Homer","Iliamna",
                "Juneau","Kenai","Ketchikan","King Salmon","Kodiak","Kotzebue",
                "Mc Grath","Nome","Northway","Palmer","Petersburg","Puntilla Lake",
                "Shemya","Sitka","Skagway","St Paul Island","Talkeetna","Tanana",
                "Utqiagvik (Barrow)","Yakutat","Gustavus","Wrangell","Unalakleet"
            ],
            "Arizona": ["Douglas Bisbee","Kingman","Phoenix","Tucson","Winslow"],
            "Arkansas": ["Fort Smith","Harrison","North Little Rock"],
            "California": [
                "Bakersfield","Bishop","China Lake","Concord","Eureka","Fresno",
                "Hayward","Long Beach","Los Angeles","Red Bluff","Redding",
                "Sacramento","Salinas","San Diego","San Francisco",
                "Sandberg","Santa Barbara","Santa Maria","Stockton"
            ],
            "Colorado": ["Alamosa","Colorado Springs","Craig","Denver","Grand Junction","Pueblo"],
            "Connecticut": ["Bridgeport","Windsor Locks"],
            "Delaware": ["Newark","Wilmington"],
            "Florida": [
                "Daytona Beach","Fort Lauderdale","Gainesville","Jacksonville",
                "Key West","Miami","Orlando","Pensacola","Tallahassee","Tampa",
                "Vero Beach","West Palm Beach"
            ],
            "Georgia": ["Alma","Athens","Atlanta","Augusta","Macon","Savannah"],
            "Hawaii": ["Hilo","Honolulu","Kahului","Kaunakakai","Lihue"],
            "Idaho": ["Boise","Lewiston","Pocatello"],
            "Illinois": ["Chicago","Moline","Peoria","Quincy","Rockford","Springfield"],
            "Indiana": ["Evansville","Fort Wayne","Indianapolis","South Bend"],
            "Iowa": ["Cedar Rapids","Des Moines","Dubuque","Sioux City","Waterloo"],
            "Kansas": ["Concordia","Dodge City","Goodland","Medicine Lodge","Topeka","Wichita"],
            "Kentucky": ["Covington","Jackson","Lexington","Louisville","Paducah"],
            "Louisiana": ["Baton Rouge","Lake Charles","New Orleans","Shreveport","Slidell"],
            "Maine": ["Bangor","Caribou","Portland"],
            "Maryland": ["Baltimore","Salisbury"],
            "Massachusetts": ["Boston","Milton","Worcester"],
            "Michigan": ["Alpena","Detroit","Flint","Grand Rapids","Houghton Lake","Lansing","Marquette","Muskegon","Sault Ste Marie"],
            "Minnesota": ["Duluth","International Falls","Minneapolis","Rochester","St Cloud"],
            "Mississippi": ["Greenville","Greenwood","Gulfport","Hattiesburg","Jackson","Meridian","Tupelo"],
            "Missouri": ["Cape Girardeau","Columbia","Kansas City","Rolla/Vichy","Springfield","St Joseph","St Louis"],
            "Montana": ["Billings","Butte","Cut Bank","Dillon","Glasgow","Great Falls","Havre","Helena","Kalispell","Miles City","Missoula"],
            "Nebraska": ["Grand Island","Lincoln","Norfolk","North Platte","Omaha","Scottsbluff","Sidney","Valentine"],
            "Nevada": ["Ely","Eureka","Las Vegas","Mercury","Reno","Winnemucca"],
            "New Hampshire": ["Concord","Mt. Washington"],
            "New Jersey": ["Atlantic City","Newark"],
            "New Mexico": ["Albuquerque","Clayton","Roswell"],
            "New York": ["Albany","Binghamton","Buffalo","Glens Falls","Islip","New York","Rochester","Syracuse"],
            "North Carolina": ["Asheville","Cape Hatteras","Charlotte","Greensboro","Hickory","Raleigh/Durham","Wilmington"],
            "North Dakota": ["Bismarck","Dickinson","Fargo","Grand Forks","Williston"],
            "Ohio": ["Akron","Cleveland","Columbus","Dayton","Mansfield","Toledo","Youngstown/Warren"],
            "Oklahoma": ["Gage","Oklahoma City","Ponca City","Tulsa"],
            "Oregon": ["Astoria","Burns","Eugene","Medford","Pendleton","Portland","Redmond","Salem"],
            "Pennsylvania": ["Allentown","Erie","Harrisburg","Philadelphia","Pittsburgh","Wilkes-Barre/Scranton","Williamsport"],
            "Puerto Rico": ["San Juan"],
            "Rhode Island": ["Providence"],
            "South Carolina": ["Anderson","Charleston","Columbia","Greer"],
            "South Dakota": ["Aberdeen","Huron","Pierre","Rapid City","Sioux Falls"],
            "Tennessee": ["Chattanooga","Clarksville","Crossville","Knoxville","Memphis","Nashville","Oak Ridge"],
            "Texas": [
                "Abilene","Amarillo","Austin/Bergstrom","Austin/City",
                "Beaumont/Port Arthur","Brownsville","Childress","College Station",
                "Corpus Christi","Dalhart","Dallas","Dallas-Fort Worth","Del Rio",
                "El Paso","Fort Worth","Galveston","Houston","Lubbock",
                "Midland","San Angelo","San Antonio","Victoria","Waco","Wichita Falls"
            ],
            "Utah": ["Salt Lake City"],
            "Vermont": ["Burlington"],
            "Virginia": ["Blacksburg","Lynchburg","Norfolk","Richmond","Roanoke","Wallops Island","Washington"],
            "Washington": ["Deer Park","Ephrata","Olympia","Quillayute","Seattle","Spokane","Yakima"],
            "West Virginia": ["Beckley","Charleston","Elkins","Huntington"],
            "Wisconsin": ["Green Bay","La Crosse","Madison","Milwaukee"],
            "Wyoming": ["Casper","Cheyenne","Lander","Rawlins","Sheridan"]
        };

        if(data[state]){
            data[state].forEach(c=>{
                let opt = document.createElement("option");
                opt.value = c;
                opt.innerHTML = c;
                city.appendChild(opt);
            });
        }
    }
    
    </script>
    """

    return render_template_string(BASE_HTML, content=content)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, roc_curve, auc, accuracy_score
import base64
from io import BytesIO

@app.route('/predict_result', methods=['POST'])
def predict_result():

    def get_float(val):
        try:
            return float(val)
        except:
            return 0

    temp = get_float(request.form.get('temperature'))
    wind = get_float(request.form.get('wind_speed'))
    wind_dir = get_float(request.form.get('wind_dir'))
    precip = get_float(request.form.get('precipitation'))
    month = get_float(request.form.get('month'))

    state = request.form.get('state')
    city = request.form.get('city')
    rain_input = request.form.get('rain')
    target = request.form.get('target')

    # ===== SIMPLE LOGIC =====
    if target == "rain":
        result = "Yes" if precip > 0.5 else "No"
        tube_value = 90 if result == "Yes" else 20

    elif target == "temperature":
        result = round((wind * 0.3 + precip * 5 + month * 2), 2)
        tube_value = result

    elif target == "wind_speed":
        result = round((temp * 0.2 + precip * 2), 2)
        tube_value = result

    elif target == "precipitation":
        result = round((temp * 0.1 + wind * 0.3), 2)
        tube_value = result

    else:
        result = "Invalid"
        tube_value = 0

    # ===== INPUT CONTRIBUTION % =====
    total = temp + wind + precip if (temp + wind + precip) != 0 else 1
    temp_p = round((temp / total) * 100, 2)
    wind_p = round((wind / total) * 100, 2)
    precip_p = round((precip / total) * 100, 2)

    content = f"""
    <div class="content-box">

        <h2>📊 Prediction Result</h2>

        <h3>🎯 {target.upper()} = {result}</h3>

        <!-- 🔥 ATTRACTIVE TUBE -->
        <div style="width:80%; margin:auto; background:#ddd; border-radius:25px; overflow:hidden;">
            <div style="
                width:{min(tube_value,100)}%;
                height:30px;
                background: linear-gradient(to right, #00b4d8, #0077b6);
                text-align:center;
                color:white;
                line-height:30px;
                font-weight:bold;">
                {min(tube_value,100)}%
            </div>
        </div>

        <!-- GRAPH 1 -->
        <h3 style="margin-top:40px;">Input vs Prediction</h3>
        <canvas id="chart1"></canvas>

        <!-- GRAPH 2 -->
        <h3>Input Contribution (%)</h3>
        <canvas id="chart2"></canvas>

        <!-- INPUT DISPLAY -->
        <h3 style="margin-top:40px;">📥 Inputs</h3>

        <p>🌡️ Temperature: {temp}</p>
        <p>💨 Wind Speed: {wind}</p>
        <p>🧭 Wind Direction: {wind_dir}</p>
        <p>🌧️ Precipitation: {precip}</p>
        <p>🌦️ Rain: {rain_input}</p>
        <p>📍 State: {state}</p>
        <p>🏙️ City: {city}</p>
        <p>📅 Month: {month}</p>

        

        <script>

        // LINE GRAPH
        new Chart(document.getElementById("chart1"), {{
            type: 'line',
            data: {{
                labels: ["Temp","Wind","Precip","Prediction"],
                datasets: [{{
                    label: "Comparison",
                    data: [{temp}, {wind}, {precip}, {tube_value}]
                }}]
            }},
            options: {{
                plugins: {{
                    title: {{
                        display: true,
                        text: "Input vs Output"
                    }}
                }}
            }}

        }});

        // PIE GRAPH
        new Chart(document.getElementById("chart2"), {{
            type: 'pie',
            data: {{
                labels: ["Temperature","Wind","Precipitation"],
                datasets: [{{
                    data: [{temp_p}, {wind_p}, {precip_p}]
                }}]
            }},
            options: {{
                plugins: {{
                    title: {{
                        display: true,
                        text: "Input Contribution (%)"
                    }}
                }}
            }}
        }});

        </script>

    </div>
    """

    return render_template_string(BASE_HTML, content=content)

# ================= RUN =================
if __name__ == '__main__':
    app.run(debug=True)