# 恢复 WSL、VS Code 和 Windows 原有代理设置

适用于 [vscode_proxy_in_wsl.md](vscode_proxy_in_wsl.md) 记录的 Windows 10 + Ubuntu + Clash for Windows 环境。本文只撤销本次调试引入的设置。无需卸载 WSL、VS Code 或 Codex，也无需删除登录凭证、模型或 MPCache 项目。

## 先选目标

| 你希望恢复到哪里 | 要做的步骤 |
|---|---|
| 临时让当前 Ubuntu 终端不用代理 | 仅执行第 1 节。新终端仍按原配置启动 |
| 仅取消 VS Code 远程服务器的代理加载，终端保留 | 第 2 节、第 3 节仅处理服务器文件、第 6 节。保留共享脚本 |
| Ubuntu 和 VS Code 都取消代理，Windows 继续使用 Clash | 第 2、3、4、6 节。若仅为 WSL 开过 Allow LAN，可把它关闭 |
| 回到本次调试前的 iKuuu 本机代理 | 第 2 至 6 节。Windows 系统代理保持开启，地址为 `127.0.0.1:7890` |

**已知的原始状态**　Windows 系统代理 `ProxyEnable=1`，`ProxyServer=127.0.0.1:7890`，`AutoConfigURL` 为空。iKuuu 仅监听 `127.0.0.1:7890`。当时 Ubuntu 终端没有查到代理环境变量。没有完整的调试前文件快照，无法保证恢复未知的旧配置。恢复网络设置后，依赖该代理的连接可能失效，已有登录状态也可能暂时保留。

## 1. 只在当前终端临时停用

**Ubuntu Bash**。只清除本次设置的变量，不会改磁盘上的配置。若原先有自己的绕过列表，请先记下或恢复其原值。

```bash
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY no_proxy NO_PROXY
unset HOST_IP PROXY_PORT
env | grep -i proxy | cut -d= -f1
```

若只想让一次请求直连，可用 `curl --noproxy '*' -I --max-time 15 https://github.com`。请求能否成功取决于当前网络。重新启用时，在共享脚本仍存在的前提下执行 `. "$HOME/.wsl-proxy.sh"`。已运行的 VS Code 扩展不随本终端的 unset 改变。

## 2. 先备份当前可用配置

在 **Ubuntu Bash** 执行。可从开始菜单打开 Ubuntu，即使 VS Code 连接失败也可以操作。

```bash
backup=$(mktemp -d "$HOME/wsl-proxy-rollback.XXXXXX")
printf '保存此备份路径 %s\n' "$backup"
for f in .bashrc .vscode-server/server-env-setup .wsl-proxy.sh; do
    if [ -f "$HOME/$f" ]; then
        cp -p -- "$HOME/$f" "$backup/${f##*/}"
    else
        printf '%s\n' "$f" >> "$backup/absent.txt"
    fi
done
ls -la "$backup"
```

记下输出路径，确认备份成功。此备份用于撤销本次回退。若你另有调试前的备份，可以用 `diff -u` 在本机对照，避免覆盖之后新增的其他设置。备份可能包含私密配置，不要上传。

**Ubuntu Bash**。检查两个启动文件里的实际引用。

```bash
for f in "$HOME/.bashrc" "$HOME/.vscode-server/server-env-setup"; do
    if [ -f "$f" ]; then
        printf '\n%s\n' "$f"
        grep -nF '.wsl-proxy.sh' "$f" || true
    fi
done
```

## 3. 删除本次加入的加载行

**Ubuntu Bash**。原方案追加的整行如下，下面这一行只用于对照，不要在终端执行。

```sh
. "$HOME/.wsl-proxy.sh"
```

以下脚本只删除完全匹配的行，跳过不存在的文件和符号链接。若只处理 VS Code，把第一行改为 `set -- "$HOME/.vscode-server/server-env-setup"`。建议在新开的交互式 Bash 终端中执行。

```bash
set -- "$HOME/.bashrc" "$HOME/.vscode-server/server-env-setup"
for f in "$@"; do
    [ -f "$f" ] || continue
    if [ -L "$f" ]; then
        printf '符号链接，跳过并请手动检查 %s\n' "$f"
        continue
    fi
    if grep -Fqx '. "$HOME/.wsl-proxy.sh"' "$f"; then
        sed -i '/^\. "\$HOME\/\.wsl-proxy\.sh"$/d' "$f"
    fi
    grep -nF '.wsl-proxy.sh' "$f" || true
done
```

若仍有输出，可能使用了 `source ~/.wsl-proxy.sh` 等其他写法。只移除本次自己添加的引用，保留无关行。不要清空整个 `.bashrc` 或删除 `.vscode-server`。

检查语法和剩余引用。Bash 配置用 Bash 检查，服务器脚本用 sh 检查。

```bash
[ ! -f ~/.bashrc ] || bash -n ~/.bashrc
[ ! -f ~/.vscode-server/server-env-setup ] || sh -n ~/.vscode-server/server-env-setup
grep -nF '.wsl-proxy.sh' ~/.bashrc ~/.profile ~/.bash_profile \
    ~/.vscode-server/server-env-setup ~/.vscode-server-insiders/server-env-setup 2>/dev/null || true
```

- **两个入口都已撤销**。若没有其他引用，`~/.wsl-proxy.sh` 可以原地保留，不会自行运行。若确认它是专为本次新建、没有其他用途，可用下方可选命令将其归档。仅在第 2 节的同一终端中执行。
- **仅撤销 VS Code 入口**。保留共享脚本。新集成终端仍会运行 `.bashrc`。为降低父进程环境继承的影响，重启后从 Windows VS Code 使用 WSL 连接命令打开项目。

```bash
if [ -n "${backup:-}" ] && [ -f "$backup/.wsl-proxy.sh" ] &&
   [ -f "$HOME/.wsl-proxy.sh" ] && [ ! -L "$HOME/.wsl-proxy.sh" ]; then
    mv -n -- "$HOME/.wsl-proxy.sh" "$backup/wsl-proxy.disabled"
fi
```

## 4. 检查可选的历史改动

**Windows 管理员 PowerShell**。之前曾建议过 7891 转发，但没有证据表明你实际添加过。先查看。

```powershell
netsh interface portproxy show all
```

只有看到下表的完整对应关系，并确认该规则是本次创建时，才执行删除。历史监听地址应以表中记录为准，即使现在网关已变化。

| 监听地址 | 监听端口 | 目标地址 | 目标端口 |
|---|---:|---|---:|
| 172.23.208.1 | 7891 | 127.0.0.1 | 7890 |

```powershell
netsh interface portproxy delete v4tov4 listenaddress=172.23.208.1 listenport=7891
netsh interface portproxy show all
```

无匹配项就跳过。不要执行 `portproxy reset`，它会影响其他项目。

- **防火墙**　未确认存在新增规则。仅在自己确实创建过规则时，打开 `wf.msc`，核对入站规则名称、程序、端口和范围，优先禁用自己新增的规则并验证。保留系统和其他应用规则。
- **WSL 全局配置**　Windows 10 不需要镜像网络。若曾按早期建议编辑 `%USERPROFILE%\.wslconfig`，只恢复当时新增或改动的 `networkingMode`、`autoProxy`、`dnsTunneling`。未改过就跳过，保留内存、CPU 和其他配置。
- **Clash**　若不再需要其他设备或 WSL 访问代理，关闭本次为此开启的 Allow LAN。若继续用 Clash，本节结束后直接前往第 6 节。

## 5. 可选：把 Windows 切回 iKuuu

1. 在 Clash for Windows 中关闭本次开启的 System Proxy、Allow LAN 和 TUN（若用过），再完全退出客户端，避免两个程序抢占 7890。
2. 打开原 iKuuu 客户端，恢复原本的本机监听及系统代理设置。若只想恢复本机访问范围，也可保留 Clash、关闭 Allow LAN，再核对监听地址。
3. 在 Windows「设置 → 网络和 Internet → 代理」检查系统代理。调试前代理处于开启状态。若客户端自动管理系统代理，优先由客户端设置，避免与注册表手动改动相互覆盖。

**Windows PowerShell** 验收：

```powershell
Get-ItemProperty 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Internet Settings' |
    Select-Object ProxyEnable, ProxyServer, AutoConfigURL
Get-NetTCPConnection -LocalPort 7890 -State Listen |
    Select-Object LocalAddress, LocalPort, OwningProcess
curl.exe -I --connect-timeout 5 --max-time 20 -x http://127.0.0.1:7890 https://github.com
```

目标值为 `ProxyEnable=1`、`127.0.0.1:7890`、空的 `AutoConfigURL`。原 iKuuu 监听地址为 `127.0.0.1`。若仍显示 `0.0.0.0` 或 `::`，核查监听进程和局域网设置。若想完全停用 Windows 代理，则需另行关闭系统代理，这与本次调试前的状态不同。

## 6. 重启并验收

保存所有 WSL 工作并停止实验。**Windows PowerShell** 执行下列命令。第一条会停止全部 WSL 发行版，第二条中的 Ubuntu 按实际名称替换。

```powershell
wsl --shutdown
wsl -d Ubuntu
```

**新开的 Ubuntu Bash** 执行：

```bash
env | grep -i proxy | cut -d= -f1
cd ~/research/mpcache-repro && code .
```

| 验收项目 | 完整回退后应看到的结果 |
|---|---|
| 新 Ubuntu 终端 | 按原记录，代理变量名列表为空 |
| VS Code WSL | 可以打开原项目，远程服务器不再从本次脚本加载变量 |
| Windows | 若切回 iKuuu，本机代理仍可用 |
| 历史端口转发 | 本次创建的 7891 规则已移除，其他规则保留 |

若仍有代理变量，先检查其他来源，如 `~/.profile`、`/etc/environment`、VS Code 终端环境设置和 Windows 传入的环境。不要直接删除其他来源的配置。能否访问 GitHub、Codex 是否仍保持登录，都不能单独证明回退成功。

## 7. 想重新启用时

先恢复 Clash 的相应监听和防火墙范围。若已归档共享脚本，使用第 2 节的备份路径复制回 `~/.wsl-proxy.sh`，再按正向文档第 6 节恢复需要的加载行，最后重启验证。若期间修改过启动文件，先比较差异，避免用旧备份整份覆盖。

[微软 WSL 网络说明](https://learn.microsoft.com/windows/wsl/networking) · [VS Code WSL 启动环境](https://code.visualstudio.com/docs/remote/wsl) · [Windows 端口转发命令](https://learn.microsoft.com/windows-server/networking/technologies/netsh/netsh-interface-portproxy)
