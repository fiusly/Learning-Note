# Windows 10 下用 WSL2 和 VS Code 配置开发代理

**适用环境**　Windows 10 22H2（19045.6466）、WSL 3.0.5.0、Ubuntu、VS Code WSL 扩展、Clash for Windows。项目目录为 `~/research/mpcache-repro`。

**本次结果**　已验证 Ubuntu 能通过 Windows 代理访问 GitHub，用户随后确认在 VS Code 的 Ubuntu 窗口中成功登录 Codex。若当前已经正常使用，无需重复执行安装或追加命令。恢复原配置请看同目录的 [reverse_proxy_in_wsl.md](reverse_proxy_in_wsl.md)。

## 1. 这次是怎样定位问题的

| 检查 | 实际观察 | 说明 |
|---|---|---|
| VS Code | Windows 本地可用，WSL 窗口登录时报 `token_exchange_failed` 和 HTTP 403 | 服务端返回地区限制。仅凭该错误不能判断扩展是否继承了代理 |
| 出口与环境变量 | `curl.exe` 和 Ubuntu 的 `curl` 查询均返回 CN，`env` 中没有代理变量 | 两次查询的地区结果相同。它们不能代表所有应用的实际网络路径 |
| Windows 系统代理 | `ProxyEnable=1`，`ProxyServer=127.0.0.1:7890` | Windows 已启用本机代理 |
| iKuuu 自有客户端 | 只监听 `127.0.0.1:7890`。Windows 显式代理访问 GitHub 返回 200，Ubuntu 访问 `172.23.208.1:7890` 超时 | WSL 的 NAT 网络无法通过宿主机网卡地址连接该回环监听端口 |
| 切换到 Clash for Windows | Windows 显示 `:::7890`，即地址 `::`、端口 `7890`。Ubuntu 显式指定代理后得到 `200 Connection established` 和 `HTTP/2 200` | 本次 IPv4 连接确实成功。判断以实际请求为准 |
| 最终验收 | 用户确认 VS Code 的 Ubuntu 环境中 Codex 已登录 | 没有单独验证每个配置项的因果关系，也未确认曾添加 7891 转发 |

Windows 10 使用下面的 NAT 方案。微软的镜像网络和自动代理同步要求 Windows 11 22H2 或更高版本。这里无需改 `.wslconfig`。规则模式和全局模式决定代理收到请求后如何转发，无法单独解决端口只监听 Windows 回环地址的问题。

## 2. 分清两个终端

- **Windows PowerShell** 的提示符类似 `PS C:\Users\Administrator>`。在这里执行 `Get-NetTCPConnection`。若 Ubuntu 提示 `command not found`，请换终端。
- **Ubuntu Bash** 的提示符类似 `用户名@主机名:~$`。在这里执行 `ip route` 和 `curl`。在 WSL 里运行 `curl.exe` 会调用 Windows 程序。
- 下文每个代码块都标有执行位置。不需要在命令前复制提示符。将代理用于有权访问的开发资源。服务的地区和账号限制仍独立适用。

## 3. 核对 Windows 代理和端口

**Windows PowerShell**

```powershell
wsl --version
wsl -l -v
Get-ItemProperty 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Internet Settings' |
    Select-Object ProxyEnable, ProxyServer, AutoConfigURL
Get-NetTCPConnection -LocalPort 7890 -State Listen |
    Select-Object LocalAddress, LocalPort, OwningProcess
curl.exe -I --connect-timeout 5 -x http://127.0.0.1:7890 https://github.com
```

在 Clash for Windows 的 **General** 页面核对 **Port**。本例用 7890，若不同，后面所有端口都要同步修改。切换客户端前退出原客户端，避免争用同一端口。

- **Allow LAN** 允许其他接口接入。只在受信任网络中使用，先检查 Windows 防火墙中的 Clash 入站规则，限制到 WSL 虚拟网卡及所需来源。避免在校园网或公共网络中开放给任意设备，不要关闭防火墙。
- **System Proxy** 影响 Windows 应用。WSL 下显式指定代理时主要依赖监听端口是否可达。无需为本方案强制开启 TUN 或全局模式。
- 若本地请求失败，先检查客户端运行状态和端口。当前 7890 直连已通过，无需再加 7891 转发。

## 4. 在 Ubuntu 测试，先不改文件

**Ubuntu Bash**

```bash
ip -4 route show default
HOST_IP=$(ip -4 route show default | awk 'NR==1 {print $3}')
printf 'Windows host = %s\n' "$HOST_IP"
```

本次为 `172.23.208.1`。重启后可能变化。若结果为空，先检查 WSL 网络，避免拼出错误地址。

```bash
curl -I --connect-timeout 5 --max-time 20 -x "http://${HOST_IP}:7890" https://github.com
```

看到 `200 Connection established` 表示代理接受了 HTTPS 隧道请求，随后 `HTTP/2 200` 表示目标站点响应成功。超时先检查网关、监听地址及防火墙。连接被拒绝时先核对端口和客户端进程。

## 5. 持久化前先检查并备份

**Ubuntu Bash**。下面是便于重建的配置。已经登录成功时，先检查现状，避免覆盖原有脚本。

```bash
for f in "$HOME/.bashrc" "$HOME/.vscode-server/server-env-setup" "$HOME/.wsl-proxy.sh"; do
    if [ -f "$f" ]; then
        printf '\n%s\n' "$f"
        grep -nF '.wsl-proxy.sh' "$f" || true
    fi
done
```

如需新建或修改，先保存现状。**现在才做的备份只能恢复到现在**，无法还原当初配置前的未知内容。

```bash
backup=$(mktemp -d "$HOME/wsl-proxy-before.XXXXXX")
printf '备份目录 %s\n' "$backup"
for f in .bashrc .vscode-server/server-env-setup .wsl-proxy.sh; do
    if [ -f "$HOME/$f" ]; then
        cp -p -- "$HOME/$f" "$backup/${f##*/}"
    else
        printf '%s\n' "$f" >> "$backup/absent.txt"
    fi
done
```

确认备份成功后继续。若脚本已经存在，先查看内容并保留其他自定义配置。

## 6. 让终端和 VS Code 共用代理

**Ubuntu Bash** 中执行 `nano ~/.wsl-proxy.sh`。首次创建时填入以下内容。相较于调试时的版本，这里避免重复追加本地绕过列表，并兼容 VS Code 启动脚本使用的 POSIX shell。

```sh
HOST_IP=$(ip -4 route show default | awk 'NR==1 {print $3}')
PROXY_PORT=7890
if [ -n "$HOST_IP" ]; then
    export http_proxy="http://${HOST_IP}:${PROXY_PORT}"
    export https_proxy="$http_proxy"
    export HTTP_PROXY="$http_proxy"
    export HTTPS_PROXY="$https_proxy"
    _skip=${no_proxy:-${NO_PROXY:-}}
    for _local in localhost 127.0.0.1 ::1; do
        case ",$_skip," in
            *,"$_local",*) ;;
            *) _skip="${_skip:+$_skip,}$_local" ;;
        esac
    done
    export no_proxy="$_skip"
    export NO_PROXY="$no_proxy"
    unset _skip _local
fi
```

按 Ctrl+O、回车、Ctrl+X 保存退出。`https_proxy` 使用 `http://` 是因为本例连接的是 HTTP 混合代理端口。把本地地址加入绕过列表有助于支持该变量的客户端直连本机 SPU 服务。

**Ubuntu Bash**。先检查语法。若第一条报错，修正后再执行下面的代码。

```bash
sh -n "$HOME/.wsl-proxy.sh"
```

```bash
mkdir -p "$HOME/.vscode-server"
touch "$HOME/.bashrc" "$HOME/.vscode-server/server-env-setup"
for f in "$HOME/.bashrc" "$HOME/.vscode-server/server-env-setup"; do
    grep -Fqx '. "$HOME/.wsl-proxy.sh"' "$f" ||
        printf '\n%s\n' '. "$HOME/.wsl-proxy.sh"' >> "$f"
done
sh -n "$HOME/.vscode-server/server-env-setup"
. "$HOME/.wsl-proxy.sh"
```

`~/.bashrc` 用于交互式 Bash。VS Code 启动 WSL 远程服务器时默认不读取普通 shell 启动脚本，因此还要单独处理 `~/.vscode-server/server-env-setup`。若文件已通过其他写法加载同一个脚本，只保留一处。Insiders 版本使用 `~/.vscode-server-insiders/server-env-setup`。

## 7. 重启和验收

1. 保存所有工作，停止正在运行的实验并关闭 WSL 窗口。下面的命令会停止所有 WSL 发行版，其他任务未完成时先不要执行。
2. **Windows PowerShell** 中运行 `wsl --shutdown`，再运行 `wsl -d Ubuntu`。名称以 `wsl -l -v` 为准。
3. **Ubuntu Bash** 中执行以下命令。此时无需显式传入 `-x`。

```bash
printf '%s\n' "$HTTP_PROXY" "$HTTPS_PROXY" "$NO_PROXY"
curl -I --connect-timeout 5 --max-time 20 https://github.com
curl -I --connect-timeout 5 --max-time 20 https://pypi.org
cd ~/research/mpcache-repro && code .
```

在 VS Code 左下角确认 `WSL: Ubuntu`。扩展面板搜索 `@id:openai.chatgpt`，确认扩展在当前工作区可用，打开 Codex 面板并检查登录状态。可让 Codex 只执行 `uname -s` 和 `pwd`，确认返回 Linux 和项目路径。终端变量本身不能证明某个扩展采纳了代理。

若终端可用但扩展失败，检查启动脚本语法、VS Code 输出面板及扩展实际运行位置。若仍有 403，保留时间、错误码和请求 ID，核对服务支持地区并联系官方支持。不要分享令牌或订阅链接。

## 参考资料

- [微软 WSL 网络与 NAT 网关](https://learn.microsoft.com/windows/wsl/networking)
- [VS Code 在 WSL 中开发及服务器启动脚本](https://code.visualstudio.com/docs/remote/wsl#_advanced-environment-setup-script)
- [OpenAI 的 WSL 使用说明](https://learn.chatgpt.com/docs/windows/wsl)
- [OpenAI 支持地区](https://help.openai.com/en/articles/7947663)
