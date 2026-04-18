import { Layout, Menu } from 'antd'
import { Link, Route, Routes, useLocation } from 'react-router-dom'
import UploadPage from './pages/UploadPage'
import Dashboard from './pages/Dashboard'
import JourneyDetail from './pages/JourneyDetail'
import NetworkGraph from './pages/NetworkGraph'

const { Header, Content } = Layout

export default function App() {
  const location = useLocation()
  const items = [
    { key: '/', label: <Link to="/">上传</Link> },
    { key: '/dashboard', label: <Link to="/dashboard">概览</Link> },
    { key: '/network', label: <Link to="/network">网络</Link> },
  ]
  return (
    <Layout style={{ minHeight: '100vh' }}>
      <Header>
        <Menu theme="dark" mode="horizontal" selectedKeys={[location.pathname]} items={items} />
      </Header>
      <Content style={{ padding: 24 }}>
        <Routes>
          <Route path="/" element={<UploadPage />} />
          <Route path="/dashboard" element={<Dashboard />} />
          <Route path="/journey/:sessionId" element={<JourneyDetail />} />
          <Route path="/network" element={<NetworkGraph />} />
        </Routes>
      </Content>
    </Layout>
  )
}
