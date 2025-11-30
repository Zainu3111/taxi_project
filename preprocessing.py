import matplotlib
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans

sample = True
sample_size = 0.5



def add_dateparts(df, col):
  df[col + "_year"] = df[col].dt.year
  df[col + "_month"] = df[col].dt.month
  df[col + "_day"] = df[col].dt.day
  df[col + "_weekday"] = df[col].dt.weekday
  df[col + "_hour"] = df[col].dt.hour
  df['is_weekend'] = df[col + "_weekday"] >= 5

def haversine_np(lat1, lon1, lat2, lon2):
  # Convert degrees to radians
  lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
  
  # Haversine formula
  dlat = lat2 - lat1
  dlon = lon2 - lon1
  a = np.sin(dlat / 2.0)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0)**2
  c = 2 * np.arcsin(np.sqrt(a))
  
  # Radius of Earth in kilometers (use 3958.8 for miles)
  r = 6371  
  return c * r

def add_trip_distance(df):
  df['trip_distance'] = haversine_np(df['pickup_latitude'],
                                      df['pickup_longitude'], 
                                      df['dropoff_latitude'], 
                                      df['dropoff_longitude'])

jfk_lonlat = -73.7781, 40.6413
lga_lonlat = -73.8740, 40.7769
ewr_lonlat = -73.1745, 40.6895
met_lonlat = -73.9632, 40.7794
wtc_lonlat = -73.0099, 40.7126

def add_landmark_dist(df, landmark_name, landmark_lonlat):
  lon, lat = landmark_lonlat
  df[landmark_name+'_drop_distance'] = haversine_np(lat, lon, df['dropoff_latitude'], df['dropoff_longitude'])

def add_landmarks(df):
  landmarks = [('jfk', jfk_lonlat),('lga', lga_lonlat),('ewr',ewr_lonlat),('met', met_lonlat),('wtc', wtc_lonlat)]
  for name, lonlat in landmarks:
    add_landmark_dist(df, name, lonlat)

def remove_outlier(df):
  return df[(df['fare_amount'] >= 1.) & 
            (df['fare_amount'] <= 500.) &
            (df['dropoff_longitude'] >= -75) &
            (df['dropoff_longitude'] <= -72) &
            (df['pickup_longitude'] >= -75) &
            (df['pickup_longitude'] <= -72) &
            (df['pickup_latitude'] >= 40) &
            (df['pickup_latitude'] <= 42) &
            (df['dropoff_latitude'] >= 40) &
            (df['dropoff_latitude'] <= 42) &
            (df['passenger_count'] >= 1) &
            (df['passenger_count'] <= 6)]

cols = ['fare_amount', 'pickup_datetime', 'pickup_longitude',
       'pickup_latitude', 'dropoff_longitude', 'dropoff_latitude',
       'passenger_count']
test_cols = ['pickup_datetime', 'pickup_longitude',
       'pickup_latitude', 'dropoff_longitude', 'dropoff_latitude',
       'passenger_count']

raw_df = pd.read_parquet('./data/sample_df.parquet')
test_df = pd.read_csv('./data/test.csv', usecols=test_cols, parse_dates=['pickup_datetime'])

if sample:
  raw_df = raw_df.sample(frac=sample_size, random_state=31)

#print(raw_df[coords_pickup].isna().sum())
#print(raw_df[coords_dropoff].isna().sum())
#
#raw_df_dropoff = raw_df['dropoff_latitude'].dropna()
#raw_df_dropoff = raw_df['dropoff_longitude'].dropna()
#
#print(raw_df_dropoff)
#print(raw_df[coords_pickup].isna().sum())
#print(raw_df[coords_dropoff].isna().sum())



raw_df = raw_df[cols]
raw_df['pickup_datetime'] = pd.to_datetime(raw_df['pickup_datetime'], errors='coerce')

train_df, val_df = train_test_split(raw_df, test_size=0.2, random_state=31)

train_df = train_df.dropna()
val_df = val_df.dropna()

train_df = remove_outlier(train_df)
val_df = remove_outlier(val_df)

add_dateparts(train_df, 'pickup_datetime')
add_dateparts(val_df, 'pickup_datetime')
add_dateparts(test_df, 'pickup_datetime')


add_trip_distance(train_df)
add_trip_distance(val_df)
add_trip_distance(test_df)


add_landmarks(train_df)
add_landmarks(val_df)
add_landmarks(test_df)

coords_pickup = ['pickup_latitude', 'pickup_longitude']
coords_dropoff = ['dropoff_latitude', 'dropoff_longitude']

kmeans1 = KMeans(n_clusters=50, random_state=31).fit(train_df[coords_pickup])
kmeans2 = KMeans(n_clusters=50, random_state=31).fit(train_df[coords_dropoff])

train_df['pickup_zone'] = kmeans1.predict(train_df[coords_pickup])
val_df['pickup_zone'] = kmeans1.predict(val_df[coords_pickup])
test_df['pickup_zone'] = kmeans1.predict(test_df[coords_pickup])

train_df['dropoff_zone'] = kmeans2.predict(train_df[coords_dropoff])
val_df['dropoff_zone'] = kmeans2.predict(val_df[coords_dropoff])
test_df['dropoff_zone'] = kmeans2.predict(test_df[coords_dropoff])


#print(train_df.columns)
#try = 
input_cols = ['passenger_count', 'pickup_datetime_year', 'pickup_datetime_month',
              'pickup_datetime_day', 'met_drop_distance', 'wtc_drop_distance',
              'pickup_datetime_weekday', 'pickup_datetime_hour', 'trip_distance',
              'jfk_drop_distance', 'lga_drop_distance', 'ewr_drop_distance',
              'pickup_longitude', 'pickup_latitude', 'pickup_zone', 'dropoff_zone',
              'dropoff_longitude', 'dropoff_latitude', 'is_weekend']
target_cols = 'fare_amount'

train_inputs = train_df[input_cols]
val_inputs = val_df[input_cols]

train_targets = train_df[target_cols]
val_target = val_df[target_cols]

test_inputs = test_df[input_cols]
#print(train_inputs)

#plt.scatter(train_inputs['pickup_longitude'], train_inputs['pickup_latitude'], 
#            c=train_inputs['pickup_zone'], cmap='tab20', s=1, alpha=0.5)
#print(raw_df.describe())
#plt.xlabel('pickup_longitude')
#plt.ylabel('pickup_latitude')
##plt.show()
train_inputs.to_parquet('train_inputs.parquet')
train_targets.to_frame().to_parquet('train_targets.parquet')
val_inputs.to_parquet('val_inputs.parquet')
val_target.to_frame().to_parquet('val_targets.parquet')
test_inputs.to_parquet('test_inputs.parquet')
