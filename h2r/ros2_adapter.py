"""Optional ROS 2 bag reader for a scalar force topic.
Run under a sourced ROS 2 environment that includes numpy/pandas.
The bag clock is not necessarily the sensor acquisition clock.
"""
import argparse
from pathlib import Path
import pandas as pd

def extract_force_bag(bag,topic,output,storage_id="sqlite3",field="data",clock="bag"):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    reader=rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(bag),storage_id=storage_id),rosbag2_py.ConverterOptions("cdr","cdr"))
    types={t.name:t.type for t in reader.get_all_topics_and_types()}
    if topic not in types:raise ValueError(f"Missing topic {topic}; found {list(types)}")
    typ=get_message(types[topic]);rows=[]
    while reader.has_next():
        name,raw,stamp=reader.read_next()
        if name!=topic:continue
        msg=deserialize_message(raw,typ)
        val=msg
        for key in field.split("."):val=getattr(val,key)
        if clock=="header":
            st=msg.header.stamp;time=st.sec+st.nanosec*1e-9
        else:time=stamp*1e-9
        rows.append({"timestamp_s":time,"force":float(val)})
    if not rows:raise ValueError("No samples")
    out=Path(output)
    if out.exists():raise FileExistsError(out)
    df=pd.DataFrame(rows)
    if not df.timestamp_s.is_monotonic_increasing or df.timestamp_s.duplicated().any():raise ValueError("Nonmonotonic bag timestamps; inspect clock source")
    df.to_csv(out,index=False)
    print("Extracted",len(df),"samples; timestamps remain absolute. Calibrate clock offset/scale against video before alignment.")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("bag");p.add_argument("--topic",required=True);p.add_argument("--output",required=True);p.add_argument("--storage-id",default="sqlite3");p.add_argument("--field",default="data");p.add_argument("--clock",choices=["bag","header"],default="bag");a=p.parse_args()
    extract_force_bag(a.bag,a.topic,a.output,a.storage_id,a.field,a.clock)
