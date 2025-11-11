import pandas as pd
import json
from datetime import datetime

# Read the complete CSV file
print("Loading complete dataset...")
df = pd.read_csv('/vercel/sandbox/uploads/minuteCaloriesWide_merged.csv')

print(f"Total rows loaded: {len(df)}")
print(f"Total columns: {len(df.columns)}")

# Initialize analysis results
analysis = {
    "dataset_info": {
        "total_rows": len(df),
        "total_columns": len(df.columns),
        "file_size_mb": 21.93
    },
    "users": {},
    "temporal_patterns": {},
    "calorie_statistics": {},
    "activity_patterns": {}
}

# Analyze unique users
unique_ids = df['Id'].unique()
analysis["dataset_info"]["unique_users"] = len(unique_ids)
print(f"\nUnique users: {len(unique_ids)}")

# Parse ActivityHour to datetime
print("\nParsing datetime information...")
df['ActivityHour_parsed'] = pd.to_datetime(df['ActivityHour'])
df['Date'] = df['ActivityHour_parsed'].dt.date
df['Hour'] = df['ActivityHour_parsed'].dt.hour
df['DayOfWeek'] = df['ActivityHour_parsed'].dt.day_name()
df['Month'] = df['ActivityHour_parsed'].dt.month

# Date range
analysis["temporal_patterns"]["date_range"] = {
    "start_date": str(df['ActivityHour_parsed'].min()),
    "end_date": str(df['ActivityHour_parsed'].max()),
    "total_days": (df['ActivityHour_parsed'].max() - df['ActivityHour_parsed'].min()).days + 1
}

print(f"Date range: {analysis['temporal_patterns']['date_range']['start_date']} to {analysis['temporal_patterns']['date_range']['end_date']}")

# Get all calorie columns (Calories00 to Calories59)
calorie_cols = [col for col in df.columns if col.startswith('Calories')]
print(f"\nCalorie columns found: {len(calorie_cols)}")

# Calculate total calories per hour (sum of all 60 minutes)
df['TotalCaloriesPerHour'] = df[calorie_cols].sum(axis=1)

# Overall calorie statistics
print("\nCalculating overall calorie statistics...")
analysis["calorie_statistics"]["overall"] = {
    "total_calories_burned": float(df['TotalCaloriesPerHour'].sum()),
    "avg_calories_per_hour": float(df['TotalCaloriesPerHour'].mean()),
    "max_calories_per_hour": float(df['TotalCaloriesPerHour'].max()),
    "min_calories_per_hour": float(df['TotalCaloriesPerHour'].min()),
    "median_calories_per_hour": float(df['TotalCaloriesPerHour'].median())
}

# Per-user statistics
print("\nAnalyzing per-user statistics...")
user_stats = []
for user_id in unique_ids:
    user_data = df[df['Id'] == user_id]
    user_stat = {
        "user_id": int(user_id),
        "total_records": len(user_data),
        "total_calories": float(user_data['TotalCaloriesPerHour'].sum()),
        "avg_calories_per_hour": float(user_data['TotalCaloriesPerHour'].mean()),
        "max_calories_per_hour": float(user_data['TotalCaloriesPerHour'].max()),
        "active_days": len(user_data['Date'].unique())
    }
    user_stats.append(user_stat)

analysis["users"]["user_statistics"] = sorted(user_stats, key=lambda x: x['total_calories'], reverse=True)

# Hourly patterns (average calories by hour of day)
print("\nAnalyzing hourly patterns...")
hourly_avg = df.groupby('Hour')['TotalCaloriesPerHour'].agg(['mean', 'median', 'std']).reset_index()
analysis["activity_patterns"]["by_hour"] = [
    {
        "hour": int(row['Hour']),
        "avg_calories": float(row['mean']),
        "median_calories": float(row['median']),
        "std_calories": float(row['std'])
    }
    for _, row in hourly_avg.iterrows()
]

# Day of week patterns
print("\nAnalyzing day of week patterns...")
dow_avg = df.groupby('DayOfWeek')['TotalCaloriesPerHour'].agg(['mean', 'sum', 'count']).reset_index()
day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
dow_avg['DayOfWeek'] = pd.Categorical(dow_avg['DayOfWeek'], categories=day_order, ordered=True)
dow_avg = dow_avg.sort_values('DayOfWeek')
analysis["activity_patterns"]["by_day_of_week"] = [
    {
        "day": row['DayOfWeek'],
        "avg_calories": float(row['mean']),
        "total_calories": float(row['sum']),
        "record_count": int(row['count'])
    }
    for _, row in dow_avg.iterrows()
]

# Minute-level analysis (which minutes have highest activity)
print("\nAnalyzing minute-level patterns...")
minute_avgs = []
for col in calorie_cols:
    minute_num = int(col.replace('Calories', ''))
    avg_val = df[col].mean()
    max_val = df[col].max()
    minute_avgs.append({
        "minute": minute_num,
        "avg_calories": float(avg_val),
        "max_calories": float(max_val)
    })

analysis["activity_patterns"]["by_minute"] = sorted(minute_avgs, key=lambda x: x['avg_calories'], reverse=True)[:10]

# Peak activity times
print("\nIdentifying peak activity times...")
peak_hours = df.nlargest(10, 'TotalCaloriesPerHour')[['Id', 'ActivityHour', 'TotalCaloriesPerHour']]
analysis["activity_patterns"]["peak_activity_hours"] = [
    {
        "user_id": int(row['Id']),
        "datetime": str(row['ActivityHour']),
        "total_calories": float(row['TotalCaloriesPerHour'])
    }
    for _, row in peak_hours.iterrows()
]

# Daily totals
print("\nCalculating daily totals...")
daily_totals = df.groupby('Date')['TotalCaloriesPerHour'].sum().reset_index()
daily_totals.columns = ['date', 'total_calories']
analysis["temporal_patterns"]["daily_totals"] = [
    {
        "date": str(row['date']),
        "total_calories": float(row['total_calories'])
    }
    for _, row in daily_totals.iterrows()
]

# Activity intensity classification
print("\nClassifying activity intensity...")
df['ActivityIntensity'] = pd.cut(
    df['TotalCaloriesPerHour'],
    bins=[0, 50, 100, 150, float('inf')],
    labels=['Low', 'Moderate', 'High', 'Very High']
)

intensity_dist = df['ActivityIntensity'].value_counts().to_dict()
analysis["activity_patterns"]["intensity_distribution"] = {
    str(k): int(v) for k, v in intensity_dist.items()
}

# Save analysis to JSON
print("\nSaving analysis results...")
with open('/vercel/sandbox/analysis_results.json', 'w') as f:
    json.dump(analysis, f, indent=2)

print("\n✅ Analysis complete! Results saved to analysis_results.json")
print(f"\nKey Findings:")
print(f"- Total calories burned across all users: {analysis['calorie_statistics']['overall']['total_calories_burned']:,.0f}")
print(f"- Average calories per hour: {analysis['calorie_statistics']['overall']['avg_calories_per_hour']:.2f}")
print(f"- Most active user burned: {analysis['users']['user_statistics'][0]['total_calories']:,.0f} calories")
print(f"- Peak activity hour: {analysis['activity_patterns']['by_hour'][0]['hour']}:00")
