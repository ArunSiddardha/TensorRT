import React, { useState, useEffect, useMemo } from 'react';
import {
  BarChart, Bar, LineChart, Line, PieChart, Pie, Cell,
  XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer, Area, AreaChart
} from 'recharts';
import Papa from 'papaparse';

function App() {
  const [data, setData] = useState([]);
  const [loading, setLoading] = useState(true);
  const [darkMode, setDarkMode] = useState(false);

  useEffect(() => {
    fetch('/minuteCaloriesWide_merged.csv')
      .then(response => response.text())
      .then(csvText => {
        Papa.parse(csvText, {
          header: true,
          dynamicTyping: true,
          complete: (results) => {
            setData(results.data.filter(row => row.Id)); // Filter out empty rows
            setLoading(false);
          }
        });
      });
  }, []);

  const stats = useMemo(() => {
    if (data.length === 0) return null;

    // Get all calorie columns
    const calorieColumns = Object.keys(data[0]).filter(key => key.startsWith('Calories'));
    
    // Calculate total calories per hour for each row
    const dataWithTotals = data.map(row => {
      const hourTotal = calorieColumns.reduce((sum, col) => sum + (parseFloat(row[col]) || 0), 0);
      return { ...row, hourTotal };
    });

    // Overall statistics
    const totalCalories = dataWithTotals.reduce((sum, row) => sum + row.hourTotal, 0);
    const avgCaloriesPerHour = totalCalories / dataWithTotals.length;
    const maxCaloriesPerHour = Math.max(...dataWithTotals.map(row => row.hourTotal));
    const minCaloriesPerHour = Math.min(...dataWithTotals.map(row => row.hourTotal));

    // Unique users
    const uniqueUsers = [...new Set(data.map(row => row.Id))];
    
    // User statistics
    const userStats = uniqueUsers.map(userId => {
      const userRows = dataWithTotals.filter(row => row.Id === userId);
      const userTotal = userRows.reduce((sum, row) => sum + row.hourTotal, 0);
      return {
        userId,
        totalCalories: userTotal,
        avgCalories: userTotal / userRows.length,
        recordCount: userRows.length
      };
    }).sort((a, b) => b.totalCalories - a.totalCalories);

    // Parse datetime and extract hour
    const dataWithTime = dataWithTotals.map(row => {
      const dateTime = new Date(row.ActivityHour);
      return {
        ...row,
        hour: dateTime.getHours(),
        dayOfWeek: dateTime.toLocaleDateString('en-US', { weekday: 'long' }),
        date: dateTime.toLocaleDateString()
      };
    });

    // Hourly patterns
    const hourlyData = Array.from({ length: 24 }, (_, hour) => {
      const hourRows = dataWithTime.filter(row => row.hour === hour);
      const avgCalories = hourRows.length > 0 
        ? hourRows.reduce((sum, row) => sum + row.hourTotal, 0) / hourRows.length 
        : 0;
      return {
        hour: `${hour}:00`,
        avgCalories: Math.round(avgCalories * 100) / 100,
        count: hourRows.length
      };
    });

    // Day of week patterns
    const daysOrder = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'];
    const dayOfWeekData = daysOrder.map(day => {
      const dayRows = dataWithTime.filter(row => row.dayOfWeek === day);
      const totalCalories = dayRows.reduce((sum, row) => sum + row.hourTotal, 0);
      const avgCalories = dayRows.length > 0 ? totalCalories / dayRows.length : 0;
      return {
        day,
        avgCalories: Math.round(avgCalories * 100) / 100,
        totalCalories: Math.round(totalCalories),
        count: dayRows.length
      };
    });

    // Daily totals for trend
    const dailyTotals = {};
    dataWithTime.forEach(row => {
      if (!dailyTotals[row.date]) {
        dailyTotals[row.date] = 0;
      }
      dailyTotals[row.date] += row.hourTotal;
    });
    
    const dailyTrendData = Object.entries(dailyTotals)
      .map(([date, total]) => ({
        date,
        totalCalories: Math.round(total)
      }))
      .sort((a, b) => new Date(a.date) - new Date(b.date));

    // Activity intensity distribution
    const intensityData = [
      { name: 'Low (0-50)', value: dataWithTotals.filter(row => row.hourTotal <= 50).length, color: '#10b981' },
      { name: 'Moderate (50-100)', value: dataWithTotals.filter(row => row.hourTotal > 50 && row.hourTotal <= 100).length, color: '#3b82f6' },
      { name: 'High (100-150)', value: dataWithTotals.filter(row => row.hourTotal > 100 && row.hourTotal <= 150).length, color: '#f59e0b' },
      { name: 'Very High (>150)', value: dataWithTotals.filter(row => row.hourTotal > 150).length, color: '#ef4444' }
    ];

    // Top 10 most active hours
    const topActiveHours = dataWithTotals
      .sort((a, b) => b.hourTotal - a.hourTotal)
      .slice(0, 10)
      .map(row => ({
        time: row.ActivityHour,
        calories: Math.round(row.hourTotal),
        userId: row.Id
      }));

    return {
      totalCalories: Math.round(totalCalories),
      avgCaloriesPerHour: Math.round(avgCaloriesPerHour * 100) / 100,
      maxCaloriesPerHour: Math.round(maxCaloriesPerHour * 100) / 100,
      minCaloriesPerHour: Math.round(minCaloriesPerHour * 100) / 100,
      totalRecords: data.length,
      uniqueUsers: uniqueUsers.length,
      userStats,
      hourlyData,
      dayOfWeekData,
      dailyTrendData,
      intensityData,
      topActiveHours
    };
  }, [data]);

  if (loading) {
    return (
      <div className="min-h-screen bg-gradient-to-br from-gray-50 to-gray-100 flex items-center justify-center">
        <div className="text-center">
          <div className="animate-spin rounded-full h-16 w-16 border-b-2 border-blue-600 mx-auto mb-4"></div>
          <p className="text-xl text-gray-700">Loading calorie data...</p>
          <p className="text-sm text-gray-500 mt-2">Analyzing 21,645 records</p>
        </div>
      </div>
    );
  }

  if (!stats) {
    return (
      <div className="min-h-screen bg-gradient-to-br from-gray-50 to-gray-100 flex items-center justify-center">
        <div className="text-center text-red-600">
          <p className="text-xl">Error loading data</p>
        </div>
      </div>
    );
  }

  return (
    <div className={darkMode ? 'dark' : ''}>
      <div className="min-h-screen bg-gradient-to-br from-gray-50 to-gray-100 dark:from-gray-900 dark:to-gray-800 p-6">
        {/* Header */}
        <div className="max-w-7xl mx-auto mb-8">
          <div className="flex justify-between items-center">
            <div>
              <h1 className="text-4xl font-bold text-gray-900 dark:text-white mb-2">
                Minute Calories Analysis Dashboard
              </h1>
              <p className="text-gray-600 dark:text-gray-400">
                Comprehensive analysis of {stats.totalRecords.toLocaleString()} hourly records from {stats.uniqueUsers} users
              </p>
            </div>
            <button
              onClick={() => setDarkMode(!darkMode)}
              className="px-4 py-2 rounded-lg bg-white dark:bg-gray-800 shadow-md hover:shadow-lg transition-shadow"
            >
              {darkMode ? '☀️ Light' : '🌙 Dark'}
            </button>
          </div>
        </div>

        {/* Key Metrics Cards */}
        <div className="max-w-7xl mx-auto grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6 mb-8">
          <div className="bg-white dark:bg-gray-800 rounded-xl shadow-lg p-6 border-l-4 border-blue-500">
            <div className="flex items-center justify-between">
              <div>
                <p className="text-sm text-gray-600 dark:text-gray-400 mb-1">Total Calories Burned</p>
                <p className="text-3xl font-bold text-gray-900 dark:text-white">
                  {stats.totalCalories.toLocaleString()}
                </p>
              </div>
              <div className="text-4xl">🔥</div>
            </div>
          </div>

          <div className="bg-white dark:bg-gray-800 rounded-xl shadow-lg p-6 border-l-4 border-green-500">
            <div className="flex items-center justify-between">
              <div>
                <p className="text-sm text-gray-600 dark:text-gray-400 mb-1">Avg Calories/Hour</p>
                <p className="text-3xl font-bold text-gray-900 dark:text-white">
                  {stats.avgCaloriesPerHour}
                </p>
              </div>
              <div className="text-4xl">📊</div>
            </div>
          </div>

          <div className="bg-white dark:bg-gray-800 rounded-xl shadow-lg p-6 border-l-4 border-purple-500">
            <div className="flex items-center justify-between">
              <div>
                <p className="text-sm text-gray-600 dark:text-gray-400 mb-1">Peak Hour Calories</p>
                <p className="text-3xl font-bold text-gray-900 dark:text-white">
                  {stats.maxCaloriesPerHour}
                </p>
              </div>
              <div className="text-4xl">⚡</div>
            </div>
          </div>

          <div className="bg-white dark:bg-gray-800 rounded-xl shadow-lg p-6 border-l-4 border-orange-500">
            <div className="flex items-center justify-between">
              <div>
                <p className="text-sm text-gray-600 dark:text-gray-400 mb-1">Active Users</p>
                <p className="text-3xl font-bold text-gray-900 dark:text-white">
                  {stats.uniqueUsers}
                </p>
              </div>
              <div className="text-4xl">👥</div>
            </div>
          </div>
        </div>

        {/* Charts Grid */}
        <div className="max-w-7xl mx-auto grid grid-cols-1 lg:grid-cols-2 gap-6 mb-8">
          {/* Hourly Pattern */}
          <div className="bg-white dark:bg-gray-800 rounded-xl shadow-lg p-6">
            <h2 className="text-xl font-bold text-gray-900 dark:text-white mb-4">
              Average Calories by Hour of Day
            </h2>
            <ResponsiveContainer width="100%" height={300}>
              <AreaChart data={stats.hourlyData}>
                <defs>
                  <linearGradient id="colorCalories" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#3b82f6" stopOpacity={0.8}/>
                    <stop offset="95%" stopColor="#3b82f6" stopOpacity={0}/>
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
                <XAxis dataKey="hour" stroke="#6b7280" />
                <YAxis stroke="#6b7280" />
                <Tooltip 
                  contentStyle={{ backgroundColor: darkMode ? '#1f2937' : '#fff', border: 'none', borderRadius: '8px', boxShadow: '0 4px 6px rgba(0,0,0,0.1)' }}
                />
                <Area type="monotone" dataKey="avgCalories" stroke="#3b82f6" fillOpacity={1} fill="url(#colorCalories)" />
              </AreaChart>
            </ResponsiveContainer>
          </div>

          {/* Day of Week Pattern */}
          <div className="bg-white dark:bg-gray-800 rounded-xl shadow-lg p-6">
            <h2 className="text-xl font-bold text-gray-900 dark:text-white mb-4">
              Average Calories by Day of Week
            </h2>
            <ResponsiveContainer width="100%" height={300}>
              <BarChart data={stats.dayOfWeekData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
                <XAxis dataKey="day" stroke="#6b7280" angle={-45} textAnchor="end" height={80} />
                <YAxis stroke="#6b7280" />
                <Tooltip 
                  contentStyle={{ backgroundColor: darkMode ? '#1f2937' : '#fff', border: 'none', borderRadius: '8px', boxShadow: '0 4px 6px rgba(0,0,0,0.1)' }}
                />
                <Bar dataKey="avgCalories" fill="#8b5cf6" radius={[8, 8, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>

          {/* Activity Intensity Distribution */}
          <div className="bg-white dark:bg-gray-800 rounded-xl shadow-lg p-6">
            <h2 className="text-xl font-bold text-gray-900 dark:text-white mb-4">
              Activity Intensity Distribution
            </h2>
            <ResponsiveContainer width="100%" height={300}>
              <PieChart>
                <Pie
                  data={stats.intensityData}
                  cx="50%"
                  cy="50%"
                  labelLine={false}
                  label={({ name, percent }) => `${name}: ${(percent * 100).toFixed(1)}%`}
                  outerRadius={100}
                  fill="#8884d8"
                  dataKey="value"
                >
                  {stats.intensityData.map((entry, index) => (
                    <Cell key={`cell-${index}`} fill={entry.color} />
                  ))}
                </Pie>
                <Tooltip 
                  contentStyle={{ backgroundColor: darkMode ? '#1f2937' : '#fff', border: 'none', borderRadius: '8px', boxShadow: '0 4px 6px rgba(0,0,0,0.1)' }}
                />
              </PieChart>
            </ResponsiveContainer>
          </div>

          {/* Top Users */}
          <div className="bg-white dark:bg-gray-800 rounded-xl shadow-lg p-6">
            <h2 className="text-xl font-bold text-gray-900 dark:text-white mb-4">
              Top 5 Most Active Users
            </h2>
            <div className="space-y-4">
              {stats.userStats.slice(0, 5).map((user, index) => (
                <div key={user.userId} className="flex items-center justify-between">
                  <div className="flex items-center space-x-3">
                    <div className={`w-8 h-8 rounded-full flex items-center justify-center text-white font-bold ${
                      index === 0 ? 'bg-yellow-500' : index === 1 ? 'bg-gray-400' : index === 2 ? 'bg-orange-600' : 'bg-blue-500'
                    }`}>
                      {index + 1}
                    </div>
                    <div>
                      <p className="text-sm font-medium text-gray-900 dark:text-white">
                        User {user.userId}
                      </p>
                      <p className="text-xs text-gray-500 dark:text-gray-400">
                        {user.recordCount} records
                      </p>
                    </div>
                  </div>
                  <div className="text-right">
                    <p className="text-lg font-bold text-gray-900 dark:text-white">
                      {user.totalCalories.toLocaleString()}
                    </p>
                    <p className="text-xs text-gray-500 dark:text-gray-400">
                      calories
                    </p>
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>

        {/* Daily Trend */}
        <div className="max-w-7xl mx-auto mb-8">
          <div className="bg-white dark:bg-gray-800 rounded-xl shadow-lg p-6">
            <h2 className="text-xl font-bold text-gray-900 dark:text-white mb-4">
              Daily Calorie Burn Trend
            </h2>
            <ResponsiveContainer width="100%" height={300}>
              <LineChart data={stats.dailyTrendData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
                <XAxis dataKey="date" stroke="#6b7280" angle={-45} textAnchor="end" height={80} />
                <YAxis stroke="#6b7280" />
                <Tooltip 
                  contentStyle={{ backgroundColor: darkMode ? '#1f2937' : '#fff', border: 'none', borderRadius: '8px', boxShadow: '0 4px 6px rgba(0,0,0,0.1)' }}
                />
                <Legend />
                <Line type="monotone" dataKey="totalCalories" stroke="#10b981" strokeWidth={2} dot={{ fill: '#10b981', r: 4 }} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Top Active Hours Table */}
        <div className="max-w-7xl mx-auto">
          <div className="bg-white dark:bg-gray-800 rounded-xl shadow-lg p-6">
            <h2 className="text-xl font-bold text-gray-900 dark:text-white mb-4">
              Top 10 Most Active Hours
            </h2>
            <div className="overflow-x-auto">
              <table className="w-full">
                <thead>
                  <tr className="border-b border-gray-200 dark:border-gray-700">
                    <th className="text-left py-3 px-4 text-sm font-semibold text-gray-700 dark:text-gray-300">Rank</th>
                    <th className="text-left py-3 px-4 text-sm font-semibold text-gray-700 dark:text-gray-300">Date & Time</th>
                    <th className="text-left py-3 px-4 text-sm font-semibold text-gray-700 dark:text-gray-300">User ID</th>
                    <th className="text-right py-3 px-4 text-sm font-semibold text-gray-700 dark:text-gray-300">Calories Burned</th>
                  </tr>
                </thead>
                <tbody>
                  {stats.topActiveHours.map((hour, index) => (
                    <tr key={index} className="border-b border-gray-100 dark:border-gray-700 hover:bg-gray-50 dark:hover:bg-gray-700">
                      <td className="py-3 px-4 text-sm text-gray-900 dark:text-white font-medium">{index + 1}</td>
                      <td className="py-3 px-4 text-sm text-gray-700 dark:text-gray-300">{hour.time}</td>
                      <td className="py-3 px-4 text-sm text-gray-700 dark:text-gray-300">{hour.userId}</td>
                      <td className="py-3 px-4 text-sm text-gray-900 dark:text-white font-bold text-right">{hour.calories}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>

        {/* Footer */}
        <div className="max-w-7xl mx-auto mt-8 text-center text-gray-600 dark:text-gray-400 text-sm">
          <p>Dashboard analyzing {stats.totalRecords.toLocaleString()} records • {stats.uniqueUsers} unique users • Data processed in real-time</p>
        </div>
      </div>
    </div>
  );
}

export default App;
